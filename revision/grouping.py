"""Label-independent deterministic Haversine grouping with explicit identity."""
import hashlib
import json
import math
from collections import Counter
from urllib.parse import quote

EARTH_RADIUS_M = 6371000.0

def entity_id(platform, record_key):
    """Compatibility helper for scoped fixture/record keys; NOT canonical place identity."""
    platform = str(platform).strip().casefold()
    record_key = str(record_key).strip()
    if platform not in {"google_maps", "foody", "fixture"} or not record_key or record_key.casefold() in {"nan", "none"}:
        raise ValueError("Require platform and stable record key; never infer from coordinates")
    return platform + ":" + quote(record_key, safe="")

def group_id(member_ids):
    members = sorted(member_ids)
    if not members or len(members) != len(set(members)):
        raise ValueError("Group members must be nonempty and unique")
    return "g:" + hashlib.sha256(json.dumps(members, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def haversine(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    value = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, max(0.0, value))))

def label_info(labels, expected_size=4):
    valid = [str(x).strip() for x in labels if x is not None and str(x).strip().casefold() not in {"", "unknown", "nan", "none", "unresolved"}]
    counts = Counter(valid)
    if len(labels) != expected_size:
        return None, 0.0, "incomplete_group"
    if not counts:
        return None, 0.0, "unknown_label"
    label, n = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0]
    purity = n / len(labels)
    if n <= len(labels)/2:
        reason = "four_label_group" if len(counts) == 4 else "tie_2_2" if sorted(counts.values()) == [2, 2] else "no_strict_majority"
        return None, purity, reason
    return label, purity, None

def make_group(rows, expected_size=4):
    ids = [r["entity_id"] for r in rows]
    label, purity, reason = label_info([r.get("label") for r in rows], expected_size)
    return {"group_id": group_id(ids), "member_ids": sorted(ids), "label": label, "purity": purity, "exclusion_reason": reason}

def build_groups(rows, group_size=4, method="haversine"):
    if group_size < 2 or method not in {"haversine", "legacy_euclidean"}:
        raise ValueError("Invalid grouping protocol")
    by_id = {r["entity_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate record IDs; automatic merging is prohibited")
    for row in rows:
        lat, lon = row["coords"]
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Invalid coordinates")
    if method == "legacy_euclidean":
        # Exact legacy grouping stays in the frozen implementation, including its tie behavior.
        import torch
        from utlis.geo_utils import _select_spatial_group_indices
        ordered = sorted(by_id)
        coords = torch.tensor([by_id[x]["coords"] for x in ordered])
        remaining = torch.arange(len(ordered))
        result = []
        while len(remaining) >= group_size:
            indices = _select_spatial_group_indices(coords, group_size, candidate_indices=remaining)
            result.append(make_group([by_id[ordered[i]] for i in indices.tolist()], group_size))
            remaining = remaining[~torch.isin(remaining, indices)]
        if len(remaining):
            result.append(make_group([by_id[ordered[i]] for i in remaining.tolist()], group_size))
        return result
    remaining = set(by_id)
    result = []
    while remaining:
        anchor = min(remaining)
        others = sorted(remaining - {anchor}, key=lambda x: (haversine(by_id[anchor]["coords"], by_id[x]["coords"]), x))
        ids = [anchor] + others[:group_size-1]
        result.append(make_group([by_id[x] for x in ids], group_size))
        remaining.difference_update(ids)
    return result
