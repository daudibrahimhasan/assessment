"""
preferences.py — persistent preference storage

Keeps track of operator-learned rules in a JSON file. Each rule is
a short imperative string like "Always include contract numbers in
KEY FACTS". These get injected into the system prompt on every
future draft generation.

The store handles deduplication and lets you list/remove rules.
"""

import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

DEFAULT_PATH = "data/preferences.json"


class PreferenceStore:
    """Simple JSON-backed store for learned operator preferences."""

    def __init__(self, path=DEFAULT_PATH):
        self.path = path
        self._data = self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return {"rules": [], "history": []}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # handle old format that only had a list
                if isinstance(data, list):
                    return {"rules": data, "history": []}
                return data
        except (json.JSONDecodeError, IOError) as e:
            logger.warning("Could not load preferences from %s: %s", self.path, e)
            return {"rules": [], "history": []}

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def add_rules(self, new_rules, source="operator_edit"):
        """Add rules, skipping exact duplicates. Records when each was added."""
        added = []
        existing = set(self._data["rules"])
        for rule in new_rules:
            rule = rule.strip()
            if rule and rule not in existing:
                self._data["rules"].append(rule)
                self._data["history"].append({
                    "rule": rule,
                    "source": source,
                    "added_at": datetime.now().isoformat(),
                })
                existing.add(rule)
                added.append(rule)

        if added:
            self._save()
            logger.info("Added %d new preference rules", len(added))
        return added

    def get_rules(self):
        """Return all active preference rules."""
        return list(self._data["rules"])

    def remove_rule(self, rule_text):
        """Remove a rule by its text. Returns True if found and removed."""
        if rule_text in self._data["rules"]:
            self._data["rules"].remove(rule_text)
            self._save()
            return True
        return False

    def clear(self):
        """Remove all rules. History is kept."""
        self._data["rules"] = []
        self._save()

    def get_history(self):
        """Return the full history of when rules were added."""
        return self._data.get("history", [])
