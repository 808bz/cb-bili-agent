"""AAVE slang RAG knowledge base for translation prompt injection."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cb_bili_agent.utils.config import project_root

SLANG_FILES = [
    "aave_slang.json",
    "cb_encyclopedia.json",
]


def load_slang_db() -> dict[str, str]:
    """Load and merge all slang dictionaries from data/."""
    data_dir = project_root() / "data"
    merged: dict[str, str] = {}
    for name in SLANG_FILES:
        path = data_dir / name
        if path.exists():
            merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


def save_slang_term(term: str, meaning: str) -> None:
    """Add or update a slang term in the user-editable dictionary."""
    path = project_root() / "data" / "aave_slang.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[term.strip()] = meaning.strip()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def format_slang_for_prompt() -> str:
    """Format full slang dictionary for LLM prompt."""
    data = load_slang_db()
    return "\n".join(f'- "{k}": {v}' for k, v in data.items())


def retrieve_relevant_slang(text: str, top_k: int = 15) -> str:
    """Retrieve slang terms that appear in transcript (simple keyword RAG)."""
    db = load_slang_db()
    text_lower = text.lower()
    matched: list[tuple[str, str]] = []

    for term, meaning in db.items():
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        if re.search(pattern, text_lower):
            matched.append((term, meaning))

    # Always include core CB terms
    core = ["Breezy", "No Cap", "Cap", "Opp", "Drip", "Slime", "On God"]
    for term in core:
        if term in db and (term, db[term]) not in matched:
            matched.append((term, db[term]))

    selected = matched[:top_k]
    if not selected:
        return format_slang_for_prompt()

    return "\n".join(f'- "{k}": {v}' for k, v in selected)
