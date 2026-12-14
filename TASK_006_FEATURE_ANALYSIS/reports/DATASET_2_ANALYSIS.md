# Dataset 2: independent exploratory analysis

Analyzed 6,000 images across 12 classes. No reliable capture/source groups in the metadata. The 14,000 images with reserved IDs were not opened and are not a formal test split. All 60 TASK-004 samples are included in the exploratory subset.

| Original label | Analyzed |
| --- | --- |
| Cell | 563 |
| Cell-Multi | 386 |
| Cracking | 282 |
| Diode | 450 |
| Diode-Multi | 52 |
| Hot-Spot | 75 |
| Hot-Spot-Multi | 74 |
| No-Anomaly | 3000 |
| Offline-Module | 248 |
| Shadowing | 317 |
| Soiling | 61 |
| Vegetation | 492 |

5,998 connected fold groups; fold sizes: {'1': 1200, '2': 1200, '3': 1200, '4': 1200, '5': 1200}. file_sha256: 2 groups, 4 member records, 1 label-conflict groups; pixel_sha256: 2 groups, 4 member records, 1 label-conflict groups.

## Most discriminative primary features

- gray_raw/max (higher, AUC 0.743, Cliff’s delta +0.487)
- gray_raw/max_minus_median (higher, AUC 0.740, Cliff’s delta +0.480)
- gray_raw/max_local3_minus_median (higher, AUC 0.736, Cliff’s delta +0.471)
- gray_raw/p99 (higher, AUC 0.732, Cliff’s delta +0.464)
- gray_raw/p99_minus_median (higher, AUC 0.727, Cliff’s delta +0.453)

Rankings include features defined for ≥95% of each class here. Full rankings, undefined counts and ordinal overlap are in the CSV files.

## Exploratory baselines

- A_hotspot_vs_healthy — gray_raw/max_local3_minus_median; f1=0.230, precision=0.338, recall=0.174, specificity=0.983, fpr=0.017, roc_auc=0.736, pr_auc=0.158; TN/FP/FN/TP=2949/51/123/26
- B_cell_vs_healthy — gray_raw/max_minus_median; f1=0.718, precision=0.751, recall=0.687, specificity=0.928, fpr=0.072, roc_auc=0.907, pr_auc=0.803; TN/FP/FN/TP=2784/216/297/652
- C_all_four_vs_healthy — gray_raw/max_minus_median; f1=0.686, precision=0.686, recall=0.686, specificity=0.885, fpr=0.115, roc_auc=0.884, pr_auc=0.784; TN/FP/FN/TP=2656/344/345/753

## Fault comparisons

Ranked by the smallest best oriented AUC across all screened features.

- Cell vs Vegetation: ceiling among screened features 0.667 (gray_raw/p99)
- Hot-Spot vs Shadowing: ceiling among screened features 0.696 (gray_raw/skewness)
- Cell-Multi vs Soiling: ceiling among screened features 0.728 (gray_robust/entropy)
- Hot-Spot-Multi vs Offline-Module: ceiling among screened features 0.742 (gray_robust/gradient_max)
- Cell-Multi vs Cracking: ceiling among screened features 0.754 (gray_raw/max_local5_minus_median)
- Cell-Multi vs Vegetation: ceiling among screened features 0.759 (gray_raw/bright_ratio_k1)
- Hot-Spot-Multi vs Diode: ceiling among screened features 0.769 (gray_robust/bright_ratio_k1)
- Hot-Spot vs Offline-Module: ceiling among screened features 0.771 (gray_robust/p90)
- Hot-Spot vs Diode: ceiling among screened features 0.776 (gray_raw/max_local5_minus_median)
- Hot-Spot-Multi vs Shadowing: ceiling among screened features 0.790 (gray_raw/local_contrast)
- Hot-Spot vs Vegetation: ceiling among screened features 0.809 (gray_raw/gradient_max)
- Cell vs Shadowing: ceiling among screened features 0.818 (gray_minmax/std)
- Hot-Spot-Multi vs Diode-Multi: ceiling among screened features 0.833 (gray_robust/gradient_mean)
- Cell vs Soiling: ceiling among screened features 0.834 (gray_raw/p99)
- Cell-Multi vs Shadowing: ceiling among screened features 0.839 (gray_raw/gradient_max)
- Cell-Multi vs Diode: ceiling among screened features 0.855 (gray_minmax/p90)
- Hot-Spot-Multi vs Vegetation: ceiling among screened features 0.856 (gray_minmax/entropy)
- Hot-Spot vs Diode-Multi: ceiling among screened features 0.857 (gray_raw/gradient_mean)
- Cell-Multi vs Diode-Multi: ceiling among screened features 0.877 (gray_robust/p90)
- Cell vs Diode: ceiling among screened features 0.881 (gray_minmax/p99)
- Cell vs Cracking: ceiling among screened features 0.887 (gray_raw/p99)
- Hot-Spot-Multi vs Soiling: ceiling among screened features 0.889 (gray_raw/bright_ratio_k2)
- Hot-Spot vs Soiling: ceiling among screened features 0.904 (gray_raw/max_local3_minus_median)
- Cell vs Diode-Multi: ceiling among screened features 0.905 (gray_minmax/gradient_mean)
- Cell-Multi vs Offline-Module: ceiling among screened features 0.918 (gray_robust/p90)
- Cell vs Offline-Module: ceiling among screened features 0.920 (gray_minmax/p90)
- Hot-Spot-Multi vs Cracking: ceiling among screened features 0.942 (gray_raw/max_minus_median)
- Hot-Spot vs Cracking: ceiling among screened features 0.953 (gray_raw/p99_minus_median)

## Primary rule fault triggers

- Cracking 254/282 (90.1%)
- Soiling 46/61 (75.4%)
- Cell-Multi 254/386 (65.8%)
- Vegetation 281/492 (57.1%)
- Cell 251/563 (44.6%)
- Diode 156/450 (34.7%)
- Shadowing 75/317 (23.7%)
- Diode-Multi 8/52 (15.4%)
- Offline-Module 10/248 (4.0%)

## Native image dimensions

| Width × height | Images |
| --- | --- |
| 24×40 | 6000 |
