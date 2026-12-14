# Classical rule protocol

Each dataset uses five internal folds (seed 42). PVF-10 connects matched filename source keys and file/pixel SHA-256 duplicate groups; Dataset 2 connects file/pixel duplicate groups and balances classes where source IDs are absent. A greedy assignment balances class and fold sizes; linked groups never cross folds. The original splits were untouched.

Each candidate uses one feature and threshold with higher or lower direction learned by maximizing positive-class F1 on four allowable folds against the healthy reference. The fifth fold is scored once. Candidate scores for ROC/PR are oriented ranks relative to the fold training distribution (midpoint empirical CDF). Undefined features predict negative and receive score −1. Reported ROC-AUC uses tied ranks and PR-AUC is the step average precision. Thresholds and per-fold results are in threshold_folds.csv. Other faults are scored only when held out; rates are trigger rates, not confirmed false positive rates.

Reported winners compare rules on the same exploratory folds. Their scores have selection optimism and are not estimates of selected model performance on independent data. No final threshold was selected.
