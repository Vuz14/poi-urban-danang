"""Compatibility wrapper for the historical misspelled ``utlis`` package.

Canonical implementations now live in :mod:`src.common.geo`. Keep this file so
old imports continue to work during Phase 0.5 migration.
"""

from src.common.geo import (  # noqa: F401
    _build_negative_groups_from_batch,
    _build_positive_group,
    _encode_neighbor_groups,
    _normalize_label,
    _resolve_group_label,
    _resolve_group_label_info,
    _select_spatial_group_indices,
    haversine_matrix_torch,
    simple_poisson_disk_sampling,
)

