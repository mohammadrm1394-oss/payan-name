# TASK-008 — CPU CNN stability

Two independent datasets; three paired seeds and five locked outer folds per dataset. No reserved or formal test pixels were accessed. Prior experiments informed the predeclared design.
Verified TASK-007 D0 pooled confusion (Healthy, HotCell, OtherFault): `[[1187, 37, 144], [106, 581, 165], [353, 246, 2206]]`. Counts were rebuilt from original-label OOF rows and matched the saved numeric tables.
Completed or reused: `{'inner': 60, 'R_reused_TASK007': 10, 'S_refit': 24, 'R_refit': 20, 'S_reused_R': 6}`. Actual desktop training invocation: 37.27 minutes; peak process working set: 797282304 bytes. This is host RAM usage, not a Pi benchmark.

## Paired stability

| Dataset | Metric | Procedure | Pooled mean ± SD | Across-fold SD | Worst seed-averaged fold |
|---|---|---|---:|---:|---|
| 0 | macro_f1 | R | 0.7702 ± 0.0114 | 0.0193 | 5 (0.7371) |
| 0 | macro_f1 | S | 0.7493 ± 0.0276 | 0.0285 | 3 (0.7035) |
| 0 | HotCell_argmax_recall | R | 0.6115 ± 0.0958 | 0.0729 | 5 (0.5049) |
| 0 | HotCell_argmax_recall | S | 0.6510 ± 0.0751 | 0.1369 | 5 (0.5049) |
| 2 | macro_f1 | R | 0.5671 ± 0.0206 | 0.0329 | 2 (0.5214) |
| 2 | macro_f1 | S | 0.5973 ± 0.0138 | 0.0637 | 4 (0.4841) |
| 2 | CellFamily_argmax_recall | R | 0.5163 ± 0.0408 | 0.1679 | 2 (0.2610) |
| 2 | CellFamily_argmax_recall | S | 0.5248 ± 0.0901 | 0.2127 | 4 (0.1982) |
| 2 | HotSpotFamily_argmax_recall | R | 0.6398 ± 0.0940 | 0.1265 | 2 (0.4943) |
| 2 | HotSpotFamily_argmax_recall | S | 0.3937 ± 0.0754 | 0.1617 | 4 (0.1667) |

Pooled paired S−R changes by seed (42, 123, 2026):

- D0 macro_f1: +0.0040, -0.0449, -0.0218
- D0 HotCell_argmax_recall: -0.0833, +0.1150, +0.0869
- D2 macro_f1: -0.0075, +0.0469, +0.0512
- D2 CellFamily_argmax_recall: +0.1570, -0.0664, -0.0653
- D2 HotSpotFamily_argmax_recall: -0.2349, -0.0872, -0.4161

## Fixed inner selections

- D0 outer 1 / inner 2: LR 0.0003 × 30 epochs, mean inner macro-F1 0.7721.
- D0 outer 2 / inner 3: LR 0.0003 × 30 epochs, mean inner macro-F1 0.7067.
- D0 outer 3 / inner 4: LR 0.0003 × 30 epochs, mean inner macro-F1 0.7440.
- D0 outer 4 / inner 5: LR 0.001 × 15 epochs, mean inner macro-F1 0.7073.
- D0 outer 5 / inner 1: LR 0.001 × 15 epochs, mean inner macro-F1 0.7843.
- D2 outer 1 / inner 2: LR 0.0003 × 30 epochs, mean inner macro-F1 0.5952.
- D2 outer 2 / inner 3: LR 0.001 × 30 epochs, mean inner macro-F1 0.6210.
- D2 outer 3 / inner 4: LR 0.001 × 30 epochs, mean inner macro-F1 0.5807.
- D2 outer 4 / inner 5: LR 0.001 × 30 epochs, mean inner macro-F1 0.6040.
- D2 outer 5 / inner 1: LR 0.0003 × 30 epochs, mean inner macro-F1 0.6141.

## Fold checks

Entries are mean across seeds for training loss at the fitted final epoch, predicted fractions and argmax recall. Reuse keeps the reference trace exactly.

- D0 fold 2, true counts: Healthy 274, HotCell 170, OtherFault 561.
  - R: Healthy: predicted 33.9%; HotCell: predicted 14.6%, recall seeds 0.453/0.671/0.829; OtherFault: predicted 51.6%; mean final training loss 0.356.
  - S: Healthy: predicted 29.8%; HotCell: predicted 14.6%, recall seeds 0.512/0.759/0.700; OtherFault: predicted 55.6%; mean final training loss 0.285.
- D0 fold 5, true counts: Healthy 274, HotCell 171, OtherFault 560.
  - R: Healthy: predicted 28.2%; HotCell: predicted 11.0%, recall seeds 0.491/0.351/0.673; OtherFault: predicted 60.8%; mean final training loss 0.325.
  - S: Healthy: predicted 28.2%; HotCell: predicted 11.0%, recall seeds 0.491/0.351/0.673; OtherFault: predicted 60.8%; mean final training loss 0.325.
- D2 fold 2, true counts: Healthy 600, CellFamily 189, HotSpotFamily 29, OtherAnomaly 382.
  - R: Healthy: predicted 51.5%; CellFamily: predicted 7.1%, recall seeds 0.132/0.497/0.153; HotSpotFamily: predicted 3.2%, recall seeds 0.517/0.345/0.621; OtherAnomaly: predicted 38.2%; mean final training loss 0.524.
  - S: Healthy: predicted 47.9%; CellFamily: predicted 15.0%, recall seeds 0.810/0.270/0.302; HotSpotFamily: predicted 1.7%, recall seeds 0.586/0.172/0.069; OtherAnomaly: predicted 35.4%; mean final training loss 0.333.
- D2 fold 3, true counts: Healthy 600, CellFamily 190, HotSpotFamily 30, OtherAnomaly 380.
  - R: Healthy: predicted 53.4%; CellFamily: predicted 10.4%, recall seeds 0.168/0.726/0.432; HotSpotFamily: predicted 13.3%, recall seeds 0.600/0.567/0.967; OtherAnomaly: predicted 22.9%; mean final training loss 0.524.
  - S: Healthy: predicted 44.3%; CellFamily: predicted 20.0%, recall seeds 0.689/0.658/0.842; HotSpotFamily: predicted 4.3%, recall seeds 0.467/0.667/0.433; OtherAnomaly: predicted 31.5%; mean final training loss 0.336.

## Desktop resources and limits

- Dataset 0: 97,779 trainable parameters, 14,745,984 Conv+Linear MACs / input.
- Dataset 2: 97,908 trainable parameters, 3,456,512 Conv+Linear MACs / input.
- New-run elapsed totals by stage: inner 21.94 min, S_refit 10.23 min, R_refit 4.86 min.
- A multiply paired with its accumulate counts as one MAC. Pooling, BN, activations, bias addition, softmax and input transforms are excluded. Reported desktop run timings include fitting and the scheduled validation/evaluation; no Raspberry Pi 4 speed, RAM or real-time claims.
- Both conflicting D2 IDs 3915/7027 remained in the same fold, with labels unchanged. Exact hashes and filename groups cannot establish physical independence. Other labels do not establish absence of a physical hotspot.
- R is fixed at 15 epochs and LR 0.001. S compares four candidates on one fixed inner holdout per outer fold, using mean inner macro-F1 across seeds. This is not full nested inner cross-validation. Refits use all four permitted outer training folds; selections are frozen before new outer evaluation.
- Accuracy and class metrics use argmax. Binary analyses explicitly state negative-set denominators (healthy only or all other dataset labels); the fixed alternate decision uses summed target probability ≥0.5 without renormalization. Zero denominators yield zero; AP uses the tied-score precision step area.
- Variability estimates are descriptive sample SDs. Outer training sets overlap; variation does not establish a cause, significance or general superiority. Seeds are paired and predictions are never pooled as independent images. No post-hoc winner or final model was selected.
