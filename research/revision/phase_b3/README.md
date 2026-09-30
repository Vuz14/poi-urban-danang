# Phase B.3 conditional protocol closure

User explicitly replaced exhaustive human mapping/pair approval with rule-based auditable taxonomy, strict primary and strict+broad sensitivity. Gate is CONDITIONAL_PASS, not proof of provenance/permissions. No annotation is manually validated. No raw dataset release is authorized.

Mapping tables contain all126 source and18 target labels with rationale/evidence. Seven specified Foody review spans are removed at the reader, preserving name/price/rating and missingness. field_lineage.csv records earliest confirmed local content stages and hashes; origin remains unverified. Appendix sample contains113 pairs: up to20 per distance bin using hash seed42003, including all16/17 pairs in the smallest strata; not ground truth. Original split, records and coordinates unchanged.

Pretraining checks: 67/67 synthetic tests PASS, research/revision/verification/20260930T084622_846329Z. Synthetic V4 and B1 cached-model forward checks PASS under source_only guard; no training or target model calls before preregistration. Initial failed regression evidence retained (target table lacked explicit evidence column and a fixture needed UTF-8); fixed before commit.

research/phase_d_preregistration.yaml is JSON-syntax YAML1.2. It fixes all11 configurations, seeds101-105, split42, epochs10, source-validation minimum/earliest tie, fixed B0/B1 no-training exception, one post-selection target report with two strata, bootstrap10000/42001, five-seed nested intervals and paired V4-vs-V2 sign-flip/effect-size plan. All55 source receipts precede first target report. No architecture/hyperparameter changes based on target outcomes.

Phase D command, run only after this protocol commit:

```
D:/poi_urban/venv/Scripts/python.exe -B scripts/run_phase_d_matrix.py --campaign-id phase_d_20260930_v1
```

Every experiment invokes scripts/run_experiment.py and creates a fresh results/revision directory. Campaign stops on errors; old checkpoints/results remain intact. Each learned model saves all improving source checkpoints, omitting only frozen CLIP state whose cached weights are hash-pinned and checked before model loading. Runtime unknown until first source epoch;45 trained runs x10 epochs plus10 fixed-baseline controls on RTX3060 Laptop6GB. No raw data or checkpoint is published.
