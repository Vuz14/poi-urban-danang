from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.graph.data.category_mapping import load_category_mapping, map_category


MAPPING_PATH = PROJECT_ROOT / "configs" / "category_mapping_v1.yaml"
OUTPUT_MD = PROJECT_ROOT / "research" / "CATEGORY_MAPPING_V1.md"
OUTPUT_CSV = PROJECT_ROOT / "research" / "category_mapping_v1_coverage.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes())
    return digest.hexdigest()


def real_pois(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "Source" in frame.columns:
        frame = frame[~frame["Source"].astype(str).str.contains("void", case=False, na=False)]
    return frame.reset_index(drop=True)


def domain_coverage(domain: str, path: Path, mapping: dict) -> tuple[list[dict], dict]:
    frame = real_pois(path)
    rows: list[dict] = []
    for category, count in frame["Category"].astype(str).value_counts().sort_index().items():
        canonical, rule = map_category(category, mapping)
        rows.append(
            {
                "domain": domain,
                "original_category": category,
                "count": int(count),
                "canonical_category": canonical,
                "matched_rule_keyword": rule,
                "mapped": bool(rule),
            }
        )
    label_counts = Counter()
    for category in frame["Category"].astype(str):
        canonical, _ = map_category(category, mapping)
        label_counts[canonical] += 1
    low_count = {
        "canonical_categories": len(label_counts),
        "canonical_categories_lt_5": sum(1 for value in label_counts.values() if value < 5),
        "canonical_categories_lt_10": sum(1 for value in label_counts.values() if value < 10),
        "canonical_categories_lt_20": sum(1 for value in label_counts.values() if value < 20),
    }
    summary = {
        "rows": len(frame),
        "original_categories": frame["Category"].astype(str).nunique(),
        "mapped_original_categories": sum(1 for row in rows if row["mapped"]),
        "unmapped_original_categories": sum(1 for row in rows if not row["mapped"]),
        "mapped_rows": sum(row["count"] for row in rows if row["mapped"]),
        "unmapped_rows": sum(row["count"] for row in rows if not row["mapped"]),
        "canonical_counts": dict(sorted(label_counts.items())),
        **low_count,
    }
    return rows, summary


def write_markdown(mapping: dict, summaries: dict[str, dict]) -> None:
    lines = [
        "# Category Mapping V1",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} Asia/Saigon.",
        "",
        "## Policy",
        "",
        "- Original CSV category values are unchanged.",
        "- Canonical labels are for supervised baselines and evaluation only.",
        "- Category labels must not be used to create graph edges in Phase 1.",
        "",
        "## Rule Order",
        "",
    ]
    for rule in mapping.get("rules", []):
        lines.append(f"- `{rule['canonical']}`: " + ", ".join(f"`{kw}`" for kw in rule.get("keywords", [])))
    lines.extend(
        [
            f"- `{mapping.get('unmapped_label', 'other_unmapped')}`: no keyword match.",
            "",
            "## Coverage Summary",
            "",
            "| domain | rows | original_categories | mapped_categories | unmapped_categories | mapped_rows | unmapped_rows | canonical_categories | lt_5 | lt_10 | lt_20 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for domain, summary in summaries.items():
        lines.append(
            f"| {domain} | {summary['rows']} | {summary['original_categories']} | {summary['mapped_original_categories']} | {summary['unmapped_original_categories']} | {summary['mapped_rows']} | {summary['unmapped_rows']} | {summary['canonical_categories']} | {summary['canonical_categories_lt_5']} | {summary['canonical_categories_lt_10']} | {summary['canonical_categories_lt_20']} |"
        )
    lines.extend(["", "## Canonical Counts", ""])
    for domain, summary in summaries.items():
        lines.append(f"### {domain}")
        lines.append("")
        lines.append("| canonical_category | count |")
        lines.append("| --- | ---: |")
        for label, count in summary["canonical_counts"].items():
            lines.append(f"| {label} | {count} |")
        lines.append("")
    lines.extend(
        [
            "## Artifact Hashes",
            "",
            "```json",
            json.dumps(
                {
                    "mapping_file": "configs/category_mapping_v1.yaml",
                    "mapping_sha256": sha256_file(MAPPING_PATH),
                    "coverage_csv": "research/category_mapping_v1_coverage.csv",
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            "```",
        ]
    )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    mapping = load_category_mapping(MAPPING_PATH)
    domains = {
        "google_maps": PROJECT_ROOT / config.TRAIN_CSV,
        "foody": PROJECT_ROOT / config.TEST_CSV,
    }
    all_rows: list[dict] = []
    summaries: dict[str, dict] = {}
    for domain, path in domains.items():
        rows, summary = domain_coverage(domain, path, mapping)
        all_rows.extend(rows)
        summaries[domain] = summary
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    write_markdown(mapping, summaries)
    print(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"WROTE {OUTPUT_MD}")
    print(f"WROTE {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
