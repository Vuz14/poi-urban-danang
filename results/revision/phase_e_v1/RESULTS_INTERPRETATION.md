# Phase-E results interpretation

Paired intervals are a prospective Phase-E amendment, not original preregistration. Earlier structural report access is disclosed in the amendment.
Only metric/stratum-specific V4-minus-V2 directions are assessed; no overall method superiority or extra comparisons.
B0/B1 are one deterministic estimate each, not five independent training seeds. Query bootstrap uncertainty remains meaningful.
Silhouette is secondary and has no CI because frozen query-level silhouette contributions are absent.
Counts and interval widths are numeric only; no small/wide thresholds. Exact sign-flip p-values and Cohen dz use the unchanged frozen function.

strict micro_hit_at_5: difference=0.0166666667; CI=[0, 0.0666666667]; dz=0.447213595; exact p=1; no_direction_supported.
strict micro_recall_at_5: difference=0.0153846154; CI=[-0.00256410256, 0.0358974359]; dz=0.730296743; exact p=0.25; no_direction_supported.
strict macro_hit_at_5: difference=0.0333333333; CI=[0, 0.133333333]; dz=0.447213595; exact p=1; no_direction_supported.
strict macro_recall_at_5: difference=0.0847222222; CI=[-0.0333333333, 0.233333333]; dz=0.549906719; exact p=0.25; no_direction_supported.
strict_broad micro_hit_at_5: difference=0.0117647059; CI=[-0.0352941176, 0.0705882353]; dz=0.239045722; exact p=1; no_direction_supported.
strict_broad micro_recall_at_5: difference=-0.00106382979; CI=[-0.0191489362, 0.0127659574]; dz=-0.0837707817; exact p=1; no_direction_supported.
strict_broad macro_hit_at_5: difference=0.0333333333; CI=[-0.1, 0.2]; dz=0.239045722; exact p=1; no_direction_supported.
strict_broad macro_recall_at_5: difference=0.0639194139; CI=[-0.137742674, 0.25]; dz=0.321724924; exact p=0.625; no_direction_supported.

Identical retrieval values across all five receipts: B0:strict, B1:strict, V4-G0:strict, V4-F0:strict, B0:strict_broad, B1:strict_broad
No claim of statistical independence for fixed baseline repeats; null dz denotes zero paired-difference SD, not zero effect.
