# Source split isolation audit

**PASS for record/native-audit-group isolation; not proof of canonical-place independence.**

- Source records retained: 4928/4928; no rows merged/deleted.
- Source train: 4202; validation: 726.
- Record ID overlap: 0; native-audit-group overlap: 0.
- Native IDs are unverified values used only for audit/split grouping, not canonical places.
- Record identity is platform-scoped Global_ID. Missing/duplicate Global_ID fails explicitly.
- Rule: sort native-audit groups; assign each entire group to validation when Random(42).random()<0.15.
  No labels, target data or target outcomes select the split. It is not class-stratified;
  per-category counts are reported without adjusting the split to make them look balanced.

| Count | Google | Foody metadata only |
|---|---:|---:|
| Duplicate native-ID groups | 799 | 0 |
| Records in those groups | 1780 | 0 |
| Exact-coordinate duplicate groups | 648 | 38 |
| Near-coordinate components at 10 m | 671 | 38 |
| Records in near-coordinate components | 3607 | 98 |
| Unresolved real-place identity records | 4928 | 225 |
| Verified canonical place IDs | 0 | 0 |

Google has 84712 within-10m pairs, including exact-coordinate
pairs; 184 have nonzero distance. **22781
near-coordinate pairs cross source splits.** They are a separate spatial-dependence risk,
not evidence that native-group isolation failed and not an instruction to merge entities.
The 10m radius is an audit definition chosen without outcomes, not a learned identity threshold.
Connected components may link chains spanning more than 10m end-to-end.

Evidence: [membership CSV](audit_20260928_b1/source_split_membership.csv),
[Google identity report](audit_20260928_b1/google_maps_identity_audit.json),
[Foody metadata identity report](audit_20260928_b1/foody_identity_audit.json).
