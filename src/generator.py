"""
generator.py — grounded draft generation

Builds prompts for Case Fact Summary generation. The actual LLM call
is optional (configurable via OPENAI_API_KEY or ANTHROPIC_API_KEY).
When no key is set, we output the fully-assembled prompt package so
you can paste it into any model manually or hook up your own client.

When a key IS available, we call the API directly and return the
generated draft.
"""

import os
import json
import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a legal document intelligence assistant for Pearson Specter Litt.

Your job is to process extracted legal document content and generate grounded draft outputs. You must never generate content that is not supported by the provided source material.

GROUNDING RULES:
- Every claim must cite a specific passage using the format [Source: <document_name>, p.<page>].
- If you cannot find supporting evidence for a point, omit it. Do not infer or fabricate.
- If a section is unclear or illegible, say so explicitly rather than guessing.

DRAFT OUTPUT FORMAT — Case Fact Summary:
1. PARTIES — All named parties from the documents.
2. KEY FACTS — Bullet list of material facts, each with a citation.
3. CRITICAL DATES — Dates mentioned, with context and citation.
4. OPEN QUESTIONS — Items that appear incomplete, illegible, or contradictory.
5. SUPPORTING EVIDENCE — The verbatim passages you relied on most.

HANDLING MESSY INPUT:
- If OCR text contains obvious corruption (e.g. "d0cumenf", "§ign3d"), correct it and flag with [OCR?].
- If a section is entirely unreadable, note: [ILLEGIBLE SECTION — manual review required].
- Partial information is acceptable; clearly mark it as incomplete.

{preferences_block}

Tone: professional, precise, neutral. No filler. No speculation."""


class DraftGenerator:
    """Generates grounded legal drafts using retrieved context."""

    def __init__(self):
        self._api_key = os.environ.get("OPENAI_API_KEY")
        self._anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

    def generate(self, context_block, preferences=None, doc_fields=None):
        """
        Build the full prompt and (optionally) call the LLM.

        Args:
            context_block: formatted retrieval context (from Retriever.format_context)
            preferences:   list of learned preference strings
            doc_fields:    structured fields dict from the processor

        Returns a dict with the draft text (or prompt package if no API key).
        """
        system = self._build_system_prompt(preferences)
        user_msg = self._build_user_message(context_block, doc_fields)

        # try calling an actual LLM if we have a key
        draft_text = None
        if self._anthropic_key:
            draft_text = self._call_anthropic(system, user_msg)
        elif self._api_key:
            draft_text = self._call_openai(system, user_msg)

        if draft_text:
            return {
                "draft": draft_text,
                "system_prompt": system,
                "user_prompt": user_msg,
                "method": "api",
            }

        # no API key — return the assembled prompt so the user can
        # paste it into whatever model they want
        return {
            "draft": self._generate_local_draft(context_block, doc_fields, preferences),
            "system_prompt": system,
            "user_prompt": user_msg,
            "method": "local_template",
        }

    def _build_system_prompt(self, preferences):
        pref_text = ""
        if preferences:
            rules = "\n".join(f"  - {r}" for r in preferences)
            pref_text = f"LEARNED PREFERENCES (apply these to the draft):\n{rules}"
        return SYSTEM_PROMPT.replace("{preferences_block}", pref_text)

    def _build_user_message(self, context_block, doc_fields=None):
        parts = ["CONTEXT (retrieved from source documents):"]
        parts.append(context_block)

        if doc_fields:
            parts.append("\nEXTRACTED FIELDS (from document processing):")
            parts.append(json.dumps(doc_fields, indent=2))

        parts.append("\nTASK: Generate a Case Fact Summary grounded in the above context only.")
        return "\n".join(parts)

    def _generate_local_draft(self, context_block, doc_fields, preferences):
        """
        When we don't have an API key, produce a template-based draft
        directly from the structured fields. It's not as good as an LLM
        output, but it shows the pipeline works end to end and gives
        the reviewer something concrete to look at.
        """
        lines = ["CASE FACT SUMMARY", "=" * 40, ""]

        if preferences:
            lines.append("APPLIED PREFERENCES:")
            for p in preferences:
                lines.append(f"  - {p}")
            lines.append("")

        # parties
        lines.append("1. PARTIES")
        if doc_fields and doc_fields.get("parties"):
            for party in doc_fields["parties"]:
                lines.append(f"   - {party}")
        else:
            lines.append("   [No parties extracted — see source documents]")
        lines.append("")

        # key facts — pull from context chunks
        lines.append("2. KEY FACTS")
        if context_block:
            # grab the first few meaningful lines from each chunk
            for chunk_text in context_block.split("[Chunk"):
                chunk_text = chunk_text.strip()
                if not chunk_text:
                    continue
                # find the source header
                header_end = chunk_text.find("]")
                if header_end > 0:
                    source_ref = "[Chunk" + chunk_text[:header_end + 1]
                    body = chunk_text[header_end + 1:].strip()
                    # take first meaningful sentence
                    sentences = [s.strip() for s in body.split(".") if len(s.strip()) > 15]
                    if sentences:
                        lines.append(f"   - {sentences[0]}. {source_ref}")
        lines.append("")

        # dates
        lines.append("3. CRITICAL DATES")
        if doc_fields and doc_fields.get("dates"):
            for d in doc_fields["dates"]:
                lines.append(f"   - {d}")
        else:
            lines.append("   [No dates extracted]")
        lines.append("")

        # open questions
        lines.append("4. OPEN QUESTIONS")
        lines.append("   - Are all parties correctly identified?")
        lines.append("   - Do any sections require manual review due to OCR quality?")
        lines.append("")

        # supporting evidence
        lines.append("5. SUPPORTING EVIDENCE")
        if context_block:
            lines.append(context_block[:1500])  # first 1500 chars
        lines.append("")

        return "\n".join(lines)

    def _call_openai(self, system, user_msg):
        """Call OpenAI chat completions. Returns None on failure."""
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self._api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.2,
                max_tokens=2000,
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.error("OpenAI call failed: %s", e)
            return None

    def _call_anthropic(self, system, user_msg):
        """Call Anthropic Claude. Returns None on failure."""
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self._anthropic_key)
            resp = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                system=system,
                messages=[{"role": "user", "content": user_msg}],
            )
            return resp.content[0].text
        except Exception as e:
            logger.error("Anthropic call failed: %s", e)
            return None
