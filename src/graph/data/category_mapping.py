from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def normalize_category_text(text: str) -> str:
    clean = strip_accents(text)
    clean = clean.replace("/", " ").replace(",", " ")
    clean = re.sub(r"\s+", " ", clean)
    return clean.strip()


def load_category_mapping(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def map_category(category: object, mapping: dict[str, Any]) -> tuple[str, str]:
    clean = normalize_category_text(str(category))
    for rule in mapping.get("rules", []):
        for keyword in rule.get("keywords", []):
            if normalize_category_text(keyword) in clean:
                return str(rule["canonical"]), str(keyword)
    return str(mapping.get("unmapped_label", "other_unmapped")), ""
