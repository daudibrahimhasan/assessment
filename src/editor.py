"""
editor.py — operator edit capture and preference extraction

This is the core of the "improvement from edits" loop. When an operator
edits a draft, we:
  1. diff the original vs edited version
  2. send the diff to an LLM to extract reusable rules
  3. (or, if no LLM is available, apply heuristic rule detection)
  4. persist those rules so future drafts automatically apply them

The heuristic fallback is important — it means the improvement loop
works even without an API key, which makes the demo self-contained.
"""

import difflib
import json
import re
import os
import logging

logger = logging.getLogger(__name__)


class EditAnalyzer:
    """Analyzes operator edits and extracts reusable preference rules."""

    def __init__(self):
        self._api_key = os.environ.get("OPENAI_API_KEY")

    def analyze(self, original, edited):
        """
        Compare original and edited drafts, extract preference rules.

        Returns:
            dict with keys:
              - diff_summary: human-readable summary of changes
              - rules: list of extracted preference strings
              - method: "llm" or "heuristic"
        """
        diff_lines = list(difflib.unified_diff(
            original.splitlines(),
            edited.splitlines(),
            fromfile="original_draft",
            tofile="operator_edited",
            lineterm="",
        ))
        diff_text = "\n".join(diff_lines)

        # count what changed
        additions = [l for l in diff_lines if l.startswith("+") and not l.startswith("+++")]
        deletions = [l for l in diff_lines if l.startswith("-") and not l.startswith("---")]

        summary = f"Changes detected: {len(additions)} additions, {len(deletions)} deletions"

        # try LLM-based extraction first
        rules = None
        if self._api_key:
            rules = self._extract_via_llm(original, edited, diff_text)
            if rules:
                return {"diff_summary": summary, "rules": rules, "method": "llm"}

        # fall back to heuristic analysis
        rules = self._extract_heuristic(additions, deletions, original, edited)
        return {"diff_summary": summary, "rules": rules, "method": "heuristic"}

    def _extract_via_llm(self, original, edited, diff_text):
        """Ask an LLM to figure out what patterns the operator is applying."""
        prompt = f"""You are analyzing edits that a legal operator made to a draft document.

Original draft:
<original>
{original}
</original>

Edited version:
<edited>
{edited}
</edited>

Diff:
{diff_text}

Extract 1-3 reusable preference rules that describe what the operator consistently changed.
Each rule should be a short imperative instruction.

Examples of good rules:
- "Always include contract reference numbers in KEY FACTS"
- "Use full date format (Month Day, Year) instead of numeric dates"
- "Add jurisdiction information when available"

Return ONLY valid JSON: {{"rules": ["rule 1", "rule 2"]}}"""

        try:
            from openai import OpenAI
            client = OpenAI(api_key=self._api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )
            text = resp.choices[0].message.content
            # parse JSON from the response
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                return data.get("rules", [])
        except Exception as e:
            logger.warning("LLM rule extraction failed: %s", e)

        return None

    def _extract_heuristic(self, additions, deletions, original, edited):
        """
        Simple pattern-based rule extraction. Not as good as LLM-based,
        but it means the improvement loop works without any API key.
        """
        rules = []

        added_text = " ".join(l[1:] for l in additions)
        deleted_text = " ".join(l[1:] for l in deletions)

        # did the operator add section numbers or references?
        if re.search(r'(?:Section|§|Art\.)\s*\d', added_text, re.IGNORECASE):
            if not re.search(r'(?:Section|§|Art\.)\s*\d', deleted_text, re.IGNORECASE):
                rules.append("Include section/article references when citing document provisions")

        # did they add specific dollar amounts?
        added_amounts = re.findall(r'\$[\d,]+', added_text)
        deleted_amounts = re.findall(r'\$[\d,]+', deleted_text)
        if len(added_amounts) > len(deleted_amounts):
            rules.append("Include specific dollar amounts in KEY FACTS when available")

        # did they change date formatting?
        # check if they went from MM/DD/YYYY to written-out dates
        if re.search(r'(?:January|February|March|April|May|June|July|August|September|October|November|December)', added_text):
            if re.search(r'\d{1,2}/\d{1,2}/\d{2,4}', deleted_text):
                rules.append("Use written date format (e.g. 'May 15, 2026') instead of numeric dates")

        # did they add party roles?
        role_words = ["plaintiff", "defendant", "vendor", "client", "landlord", "tenant"]
        added_roles = sum(1 for w in role_words if w in added_text.lower())
        if added_roles >= 2:
            rules.append("Identify party roles (plaintiff, defendant, vendor, etc.) alongside names")

        # did the operator restructure — e.g. add bullet points where there were none?
        added_bullets = added_text.count("- ") + added_text.count("• ")
        deleted_bullets = deleted_text.count("- ") + deleted_text.count("• ")
        if added_bullets > deleted_bullets + 2:
            rules.append("Use bullet-point formatting for listing facts and dates")

        # if we couldn't detect anything specific, note that
        if not rules:
            rules.append("Operator made edits — review diff for manual rule extraction")

        return rules

    def build_meta_prompt(self, original, edited):
        """
        Convenience method: returns the full meta-prompt for external
        LLM use (e.g. if you want to paste it into Claude manually).
        """
        diff = list(difflib.unified_diff(
            original.splitlines(),
            edited.splitlines(),
            lineterm="",
        ))
        diff_text = "\n".join(diff)

        return f"""Analyze the following edits to a legal draft and extract 1-3 reusable rules.

ORIGINAL:
{original}

EDITED:
{edited}

DIFF:
{diff_text}

Return JSON: {{"rules": ["...", "..."]}}"""
