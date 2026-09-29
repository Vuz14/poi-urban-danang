# Phase B.2 evidence

Scope: source cross-split coordinate triage and source/target text metadata lineage only. No training, embeddings, retrieval metrics, graph edits or manuscript edits. All artifacts live in the isolated revision worktree.

- COORDINATE_TRIAGE_REPORT.md and HUMAN_REVIEW_INSTRUCTIONS.md
- audit_20260929_b2_v2/coordinate_human_review_queue.csv
- audit_20260929_b2_v2/split_isolation_proof.json
- TEXT_FIELD_LINEAGE_REPORT.md and v2 field-level CSVs
- DATA_GATE_DECISION.json

Run from D:/poi_urban_revision, using a NEW run ID each time:

```
D:/poi_urban/venv/Scripts/python.exe -B scripts/audit_revision_phase_b2.py --run-id UNIQUE_NEW_ID
D:/poi_urban/venv/Scripts/python.exe -B scripts/verify_revision_phase_b.py
D:/poi_urban/venv/Scripts/python.exe -B scripts/run_experiment.py data-gate
```

The first audit is superseded by v2 for Foody lineage candidate serialization. Its reports are retained, not overwritten. Current code SHA-256 and input/output hashes appear in v2/run_manifest.json; the base commit is pre-B.2 because the audit preceded the commit. Collection dates and script execution dates are not inferred from audit timestamps.
