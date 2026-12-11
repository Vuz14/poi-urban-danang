# Zero-Distance Edge Audit

Scope: Google source-train full-context graph.

- Unique coordinates: `1597`
- Coordinate groups with >=2 POIs: `435`
- POIs in those groups: `2288`
- Zero-distance edge rate: `0.475847`
- Candidate duplicate rate: `0.593103`
- Co-located-but-distinct rate: `0.367816`
- Unresolved rate: `0.039080`

No coordinates were deleted, collapsed in the primary graph, or jittered.

Source-only ablation variants:

1. Raw co-location graph.
2. Verified-duplicate-collapsed graph.
3. Raw graph with `is_zero_distance` and `co_location_group_size` edge attributes.

Variant selection is allowed only by Google validation.
