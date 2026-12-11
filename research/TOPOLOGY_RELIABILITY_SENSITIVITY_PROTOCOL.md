# Topology Reliability Sensitivity Protocol

Last updated: 2026-07-26 Asia/Saigon.

## Scope

This is a predeclared source-only sensitivity protocol for Phase 1 official
preparation. It does not run official five-seed experiments.

## Motivation

Reviewing five large coordinate groups does not resolve all `435`
duplicate-coordinate groups in the Google source-train graph. Phase 1 must
therefore treat zero-distance topology as a reliability risk, not as a solved
data-cleaning issue.

## Candidate Variants

1. `raw_full_context_spatial_graph`

   Use the repaired full-context graph exactly as built from all real POIs.
   Zero-distance edges remain present and are reported.

2. `topology_reliability_limited_zero_distance_graph`

   A source-only sensitivity variant that removes or limits zero-distance
   connections inside unusually large coordinate groups. The exact threshold and
   rule must be declared before running the variant. Suggested starting rule:
   apply only to groups with at least `49` POIs, matching the Phase 1D-close
   large-group review packet.

3. `heuristic_candidate_duplicate_collapsed_graph`

   Exploratory only. This is not a verified graph and must not be reported as
   human-verified unless completed coordinate-group review evidence supports it.

## Selection Policy

- Use Google source validation only.
- Never use Foody to choose graph topology, variant, threshold, architecture,
  checkpoint, or hyperparameter.
- Report Foody only after source-selected choices are frozen.

## Reporting Requirements

Every topology variant report must include:

- graph artifact path and SHA-256;
- zero-distance edge count/rate;
- group-size threshold or rule;
- whether `edge_attr` is consumed by the model;
- source-validation selection metric;
- Foody report-only metrics, if evaluated after source selection.

## Current Status

Protocol declared. No official five-seed run has been started.
