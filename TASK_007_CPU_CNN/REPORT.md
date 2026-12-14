# TASK-007 — CPU CNN feasibility

Complete exploratory out-of-fold predictions: 11,025 (D0: 5,025; D2: 6,000), in separate models. No formal test or reserved image entered this experiment.
Total training time: 149.0 s; training command wall time including input validation, smoke checks, caching and held-fold inference: 228.3 s.

## Multiclass argmax

| Dataset | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| 0 | 0.791 | 0.779 | 0.765 |
| 2 | 0.717 | 0.638 | 0.590 |

### Recall by original candidate subtype

- D0 hot cell: 581/852 (68.2%)
- D2 Cell: 272/563 (48.3%)
- D2 Cell-Multi: 175/386 (45.3%)
- D2 Hot-Spot: 41/75 (54.7%)
- D2 Hot-Spot-Multi: 50/74 (67.6%)

## Matched binary comparisons

| Comparison | Method | TP / FP / FN / TN | Precision | Recall | F1 | AP |
|---|---|---|---:|---:|---:|---:|
| hot_cell_vs_healthy | CNN | 562 / 23 / 290 / 1345 | 0.961 | 0.660 | 0.782 | 0.923 |
| hot_cell_vs_healthy | TASK-006 | 726 / 150 / 126 / 1218 | 0.829 | 0.852 | 0.840 | 0.936 |
| A_hotspot_vs_healthy | CNN | 77 / 92 / 72 / 2908 | 0.456 | 0.517 | 0.484 | 0.502 |
| A_hotspot_vs_healthy | TASK-006 | 26 / 51 / 123 / 2949 | 0.338 | 0.174 | 0.230 | 0.158 |
| B_cell_vs_healthy | CNN | 418 / 20 / 531 / 2980 | 0.954 | 0.440 | 0.603 | 0.826 |
| B_cell_vs_healthy | TASK-006 | 652 / 216 / 297 / 2784 | 0.751 | 0.687 | 0.718 | 0.803 |
| C_all_four_vs_healthy | CNN | 564 / 145 / 534 / 2855 | 0.795 | 0.514 | 0.624 | 0.760 |
| C_all_four_vs_healthy | TASK-006 | 753 / 344 / 345 / 2656 | 0.686 | 0.686 | 0.686 | 0.784 |

### Dominant multiclass errors by original class

- D0 hot cell → OtherFault: 165/852 (19.4%)
- D0 healthy panel → OtherFault: 144/1368 (10.5%)
- D0 Debris cover → Healthy: 142/369 (38.5%)
- D0 hot cell → Healthy: 106/852 (12.4%)
- D0 bottom dirt → Healthy: 84/340 (24.7%)
- D2 No-Anomaly → OtherAnomaly: 185/3000 (6.2%)
- D2 Cell → OtherAnomaly: 173/563 (30.7%)
- D2 Cell-Multi → OtherAnomaly: 164/386 (42.5%)
- D2 Offline-Module → Healthy: 132/248 (53.2%)
- D2 Shadowing → Healthy: 131/317 (41.3%)

### Conflicting Dataset 2 duplicate

- 3915, fold 2: Cell-Multi → OtherAnomaly.
- 7027, fold 2: Cracking → OtherAnomaly.
Same pixels under different targets make at least one of these two argmax cases wrong under identical predictions. Both stayed together. Their label conflict also gives contradictory supervision in the four training partitions that contain them. No deletion or change was applied; their effect on model fitting was not estimated.

## Desktop resource use

| Dataset | Parameters | Fold 5 state bytes | Time for 5 folds (s) | Batch-1 median / p95 (ms) |
|---|---:|---:|---:|---:|
| 0 | 97,779 | 401,621 | 110.7 | 0.310 / 0.704 |
| 2 | 97,908 | 402,133 | 38.3 | 0.178 / 0.486 |

Fold 5 model, 20 warmups plus 200 timed inference-mode calls; preprocessing excluded; not Raspberry Pi timing.

## Protocol and limits

- Dataset-specific gray_raw decode was verified against TASK-006 on 22 crops. Both inputs are divided by 255; D0 uses bilinear fitting to 64×64 with centered edge padding, retaining original crop pixels (the TASK-006 padding mask is only used for verification of feature statistics). D2 uses stored H40 × W24 orientation. No source images are included in reports.
- Five frozen folds per dataset; group isolation uses available filename and exact-duplicate metadata and cannot establish physical independence. No held-fold fitting, epoch selection, threshold tuning or normalization. Each fold used final epoch 15.
- Zero-denominator precision, recall and F1 return zero. Balanced accuracy is macro recall over fixed mapped classes. Confusion rows normalize by true class count. Subtype recall and competing-fault argmax triggers use multiclass argmax, separate from binary recall.
- Binary comparisons filter on true labels and use the sum of target softmax probabilities at 0.5 with all other probability mass retained. Classical fixed decisions use the original fold thresholds and directions. Classical AP uses oriented, fold-training empirical percentiles as in TASK-006. Both APs integrate tied-score precision steps, independent of their threshold.
- CNN and classical rules use different supervision. Classical features were selected during TASK-006 exploration of these same folds. Fixed operating points and prior exploratory use preclude an unbiased superiority claim. OtherFault/OtherAnomaly do not prove the absence of a physical hotspot; predictions are crop labels and cannot establish localization or temperature.

See README.md for commands and the metrics CSVs for full tables.
