from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data.image_lookup import (
    IMAGE_LOOKUP_CANONICAL,
    IMAGE_LOOKUP_LEGACY,
    iter_candidate_matches,
    resolve_poi_image_files,
)


OUTPUT_CSV = PROJECT_ROOT / "research" / "poi_image_key_audit.csv"
OUTPUT_MD = PROJECT_ROOT / "research" / "POI_IMAGE_KEY_AUDIT.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_real_poi_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if "Source" not in frame.columns:
        return frame.reset_index(drop=True)
    mask = ~frame["Source"].astype(str).str.contains("void", case=False, na=False)
    return frame[mask].reset_index(drop=True)


def unreadable_files(paths: tuple[Path, ...]) -> list[str]:
    bad: list[str] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError):
            bad.append(path.name)
    return bad


def audit_domain(domain: str, csv_path: Path, image_dir: Path) -> tuple[list[dict], dict]:
    frame = is_real_poi_frame(pd.read_csv(csv_path))
    rows: list[dict] = []
    summary = Counter()
    summary["total_real_poi"] = len(frame)

    for row_idx, row in frame.iterrows():
        legacy = resolve_poi_image_files(row, image_dir, IMAGE_LOOKUP_LEGACY)
        canonical = resolve_poi_image_files(row, image_dir, IMAGE_LOOKUP_CANONICAL)
        candidate_details = list(iter_candidate_matches(row, image_dir, IMAGE_LOOKUP_CANONICAL))

        matched_by = canonical.key_name if canonical.available else ""
        if matched_by and matched_by not in {"Global_ID", "RestaurantID"}:
            summary["match_by_other_key"] += 1
            match_bucket = "other_key"
        elif matched_by == "Global_ID":
            summary["match_by_global_id"] += 1
            match_bucket = "Global_ID"
        elif matched_by == "RestaurantID":
            summary["match_by_restaurantid"] += 1
            match_bucket = "RestaurantID"
        else:
            summary["unmatched"] += 1
            match_bucket = "unmatched"

        if legacy.available:
            summary["legacy_restaurantid_matches"] += 1
        if canonical.available:
            summary["canonical_matches"] += 1
        if len(canonical.files) > 1:
            summary["multiple_files"] += 1

        bad = unreadable_files(canonical.files)
        summary["corrupt_unreadable_files"] += len(bad)

        all_candidate_hits = [
            f"{key_name}:{key_value}={len(files)}"
            for key_name, key_value, files in candidate_details
            if files
        ]
        rows.append(
            {
                "domain": domain,
                "row_index": row_idx,
                "global_id": row.get("Global_ID", ""),
                "restaurant_id": row.get("RestaurantID", ""),
                "canonical_status": canonical.status if not bad else "matched_with_unreadable",
                "canonical_match_bucket": match_bucket,
                "canonical_key_used": canonical.key_used,
                "canonical_file_count": len(canonical.files),
                "canonical_files": "|".join(path.name for path in canonical.files),
                "legacy_available": bool(legacy.available),
                "legacy_key_used": legacy.key_used,
                "legacy_file_count": len(legacy.files),
                "all_candidate_hits": "|".join(all_candidate_hits),
                "unreadable_files": "|".join(bad),
            }
        )

    summary_dict = dict(summary)
    summary_dict["csv_path"] = str(csv_path.relative_to(PROJECT_ROOT))
    summary_dict["csv_sha256"] = sha256_file(csv_path)
    summary_dict["image_dir"] = str(image_dir.relative_to(PROJECT_ROOT))
    summary_dict["image_file_count"] = len([p for p in image_dir.glob("*.jpg")])
    return rows, summary_dict


def write_markdown(summaries: dict[str, dict]) -> None:
    lines = [
        "# POI Image Key Audit",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} Asia/Saigon.",
        "",
        "## Lookup Policy",
        "",
        "- `legacy_image_lookup`: uses `RestaurantID` only.",
        "- `canonical_image_lookup`: tries `Global_ID` first, then `RestaurantID`, then audit-confirmed alternate ID fields.",
        "- The audit is evidence-only and does not modify CSVs, images, checkpoints, or old results.",
        "",
        "## Summary",
        "",
        "| domain | total_real_poi | match_by_Global_ID | match_by_RestaurantID | match_by_other_key | unmatched | multiple_files | corrupt_unreadable_files | legacy_RestaurantID_matches | canonical_matches | image_file_count |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for domain, summary in summaries.items():
        lines.append(
            "| {domain} | {total} | {gid} | {rid} | {other} | {unmatched} | {multi} | {bad} | {legacy} | {canonical} | {file_count} |".format(
                domain=domain,
                total=summary.get("total_real_poi", 0),
                gid=summary.get("match_by_global_id", 0),
                rid=summary.get("match_by_restaurantid", 0),
                other=summary.get("match_by_other_key", 0),
                unmatched=summary.get("unmatched", 0),
                multi=summary.get("multiple_files", 0),
                bad=summary.get("corrupt_unreadable_files", 0),
                legacy=summary.get("legacy_restaurantid_matches", 0),
                canonical=summary.get("canonical_matches", 0),
                file_count=summary.get("image_file_count", 0),
            )
        )
    lines.extend(
        [
            "",
            "## Inputs",
            "",
            "```json",
            json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
            "## Conclusion",
            "",
            "Use `legacy` mode to reproduce the historical loader behavior. Use `canonical` mode only in explicitly named new runs/artifacts.",
        ]
    )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    summaries: dict[str, dict] = {}
    domains = {
        "google_maps": (PROJECT_ROOT / config.TRAIN_CSV, PROJECT_ROOT / config.TRAIN_IMAGE_DIR),
        "foody": (PROJECT_ROOT / config.TEST_CSV, PROJECT_ROOT / config.TEST_IMAGE_DIR),
    }
    for domain, (csv_path, image_dir) in domains.items():
        rows, summary = audit_domain(domain, csv_path, image_dir)
        all_rows.extend(rows)
        summaries[domain] = summary

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    write_markdown(summaries)
    print(f"WROTE {OUTPUT_MD}")
    print(f"WROTE {OUTPUT_CSV}")
    print(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
