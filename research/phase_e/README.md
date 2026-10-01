# Phase-E aggregation implementation

Amendment commit: fe18dfb189659c3cc36c9ec86856a15cea15ee3b. It is prospective to Phase-E comparative aggregation, not originally preregistered and not claimed to precede earlier structural report access. See ../PHASE_E_AMENDMENT.md.

Implementation and tests were prepared using only source/protocol files and synthetic fixtures. Commit this implementation before applying it to any real report. The runner requires a clean implementation/research tree and an earlier ancestor clarification commit. It validates all55 source selections,55 completion receipts and110 sealed report sets before aggregation. Raw target paths are denied throughout. B0/101 adoption remains explicitly historical with unknown child exit.

The four frozen paired-inference metrics are micro/macro Hit@5 and micro/macro true Recall@5. The frozen statistics.py remains unchanged: trainable mean/sampleSD and nested seed/query CIs, baseline query bootstrap, Cohen dz and32-sign-assignment exact two-sided p-values all reuse those functions. Seed IDs101-105 are sorted; query IDs and class labels are lexicographically sorted. New paired CIs use numpy Generator(PCG64(42001)); draw five seed pairs then one shared class-stratified query sample per replicate;10000 replicates; linear .025/.975 quantiles; reset per stratum. The RNG and NumPy version are recorded. Pairing mismatch fails without filtering.

Silhouette is secondary. Its existing scalar and retained IDs are validated, and mean/sampleSD are descriptive across training seeds when defined. Query-level silhouette contributions/embeddings are not saved, so there is no silhouette CI or paired silhouette inference. Undefined values are explicit nulls with reasons. B0/B1 must have identical checkpoints and reports across their five receipts; they are summarized once, without independent training-seed SD. Their uncertainty is query-level only.

Exact reconciliation reconstructs candidate relevant counts, top5 contributions, class supports and every retrieval aggregate using the original evaluator's arithmetic ordering. No tolerance masks changed metric values. Stored per-run trainable bootstrap intervals are hash-verified with their frozen settings/IDs; new aggregate intervals are computed by the frozen routine. No evaluator, grouping, preprocessing, model, selected checkpoint, report, original preregistration or Stage2 guard was modified.

Synthetic suite:121/121 PASS,30.534s unittest,38.047s process. Twelve new tests cover exact reconciliation, baseline repeats, deterministic10000-replicate paired fixtures, shared RNG draws, order invariance, eligibility failure, zero-variance/null dz, unchanged sign-flip inference and a full55-job sealed-fixture export. The full export fixture mocks bootstrap replicate counts down to2 for speed; a separate paired test exercises10000. Tests never open real reports or raw Foody.

Apply only the committed implementation:

```powershell
Set-Location 'D:\poi_urban_revision'
$env:PYTHONIOENCODING = 'utf-8'
& 'D:\poi_urban\venv\Scripts\python.exe' -B scripts/aggregate_phase_e.py --run-id phase_e_v1
```

The output directory is exclusive and all files are marked read-only after sealing. aggregate_manifest.json records every explicit input artifact and generated output hash, plus clarification/implementation commits. Its own checksum lives in aggregate_manifest.sha256 to avoid a recursive self-hash. Inputs are rehashed before sealing. Numeric CI widths and raw class counts are exported without categorical thresholds. Claims are metric/stratum-specific V4-minus-V2 directions only; no additional comparisons or overall superiority claim.
