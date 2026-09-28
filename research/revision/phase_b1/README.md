# Phase B.1 data-gate review packet

**Decision: BLOCKED for training, Foody model/embedding/retrieval evaluation and Phase D.**
Six automated engineering checks passed. Eight human/provenance gates remain unresolved;
126 source and 18 target taxonomy proposals have no human approval.

Requested deliverables:

- [126-label human review queue](mapping_review_queue.csv) ? 18 strict, 71 broad, 23 weak, 14 fallback; none approved.
- [Review rubric/instructions](MAPPING_REVIEW_INSTRUCTIONS.md) and [target vocabulary proposals](target_taxonomy_review_queue.csv).
- [Split-leakage report](SPLIT_LEAKAGE_REPORT.md) ? 4,202/726 source records, zero native-group overlap; near-coordinate cross-split risk reported separately.
- [Target/source text audit](TARGET_TEXT_AUDIT.md) ? explicit category metadata removed from both platforms; retained span origin unresolved.
- [Image audit](IMAGE_AUDIT.md) ? actual decode/preprocessing and null/mask manifests; no embeddings.
- [Unresolved evidence checklist](UNRESOLVED_EVIDENCE.md) and [machine-readable requests](unresolved_evidence_checklist.json).
- [Exact data-gate decision](DATA_GATE_DECISION.json) and [automated evidence](automated_gate_evidence.json).
- [Updated data card](../../DATA_CARD.md).

## Reproducible commands

From D:/poi_urban_revision:

```powershell
D:\poi_urban\venv\Scripts\python.exe -B scripts\audit_revision_phase_b1.py --run-id UNIQUE_NEW_METADATA_AUDIT_ID
D:\poi_urban\venv\Scripts\python.exe -B scripts\verify_revision_phase_b.py
D:\poi_urban\venv\Scripts\python.exe -B scripts\run_experiment.py data-gate
```

The metadata audit forbids model/retrieval imports. It reads original data only, writes a new
isolated directory, and refuses an existing run ID. The verification suite uses synthetic
fixtures only (48 tests passed). The data gate intentionally exits with code 2.
No training or target-model command was run. The audit's console progress was returned by
the execution tool; its run manifest contains command/environment/code/output hashes. No
model-performance result exists in this packet.

## Policy changes and limits

The source-row ID is Global_ID scoped by platform, not a canonical place. Native IDs only
isolate audit groups across source splits; records are not merged/deleted. All real-place
identities remain unresolved. The source split is label-independent and reports imbalance.
Weak/fallback and broad are excluded from strict primary retrieval; other cohorts are named
sensitivities. Text is reconstructed from an allowlist, not cleansed by replacing a ground-truth
word. Photos now follow the cached CLIP preprocessor specification, not Phase B ImageNet photo
normalization. None of these changes were selected using target model outcomes.

Reviewers must supply original collection/date/method/terms/lineage and text-generation evidence.
Metadata counts and successful image decoding do not establish rights, semantic correctness,
canonical identity, or absence of spatial dependence. Natural words in reviews may carry venue
semantics; forbidden label fields are structurally excluded, not all semantically related words.
