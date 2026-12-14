# Intensity representations and mask sensitivity

PVF-10 retains source RGB for visualization and scalar per-channel statistics. Display luma is 0.299R + 0.587G + 0.114B. Pseudocolor luma may not preserve temperature ordering. Mask only RGB (0,0,0) regions that are 4-connected to the crop boundary; interior black and all nonzero dark pixels are retained. No dark-region label ground truth exists. SMALL flags foreground under 10% of pixels; EMPTY flags no foreground; undefined features remain blank.

Dataset 2 uses native full-frame 24×40 (width × height) grayscale with no analysis resize. Robust normalization uses per-image, foreground P2 and P98 in x'=clip((x−P2)/(P98−P2),0,1); min–max uses the same equation with min/max. Degenerate denominators give zero. CLAHE was not used: no available CLAHE implementation in the existing environment, and small native crops make local tiles a separate choice for study. Figure magnification is nearest-neighbor for display only.

Dataset 0 mask diagnostics: {'total': 5025, 'removed_padding': 4996, 'empty': 0, 'small': 0, 'with_retained_dark': 0}. A valid border-connected RGB (0,0,0) panel pixel can be dropped; the metadata do not provide a foreground ground truth.

Whole-crop sensitivity, computed on the same training TIFFs (all intensity units are display code values):

| Feature | Median change | P95 abs. change | Share changed |
| --- | --- | --- | --- |
| median | 4.093 | 24.207 | 99.3% |
| p99_minus_median | -1.805 | 21.591 | 99.4% |
| max_minus_median | -4.093 | 24.207 | 99.3% |

| Dataset | Comparison | Representation | Top feature / AUC | Matched rule feature / AUC | Best OOF F1 |
| --- | --- | --- | --- | --- | --- |
| 0 | hot_cell_vs_healthy | gray_raw | max_local3_minus_median: 0.948 | max_local3_minus_median: 0.948 | 0.840 |
| 0 | hot_cell_vs_healthy | gray_minmax | max_local3_minus_median: 0.918 | max_local3_minus_median: 0.918 | 0.818 |
| 0 | hot_cell_vs_healthy | gray_robust | p95: 0.851 | max_local3_minus_median: 0.762 | 0.659 |
| 2 | A_hotspot_vs_healthy | gray_raw | max: 0.743 | max_local3_minus_median: 0.736 | 0.230 |
| 2 | A_hotspot_vs_healthy | gray_minmax | gradient_mean: 0.617 | max_local3_minus_median: 0.598 | 0.123 |
| 2 | A_hotspot_vs_healthy | gray_robust | entropy: 0.629 | max_local3_minus_median: 0.588 | 0.119 |
| 2 | B_cell_vs_healthy | gray_raw | max_minus_median: 0.907 | max_minus_median: 0.907 | 0.718 |
| 2 | B_cell_vs_healthy | gray_minmax | p90: 0.881 | max_minus_median: 0.817 | 0.665 |
| 2 | B_cell_vs_healthy | gray_robust | p95: 0.803 | max_minus_median: 0.700 | 0.472 |
| 2 | C_all_four_vs_healthy | gray_raw | max_minus_median: 0.884 | max_minus_median: 0.884 | 0.686 |
| 2 | C_all_four_vs_healthy | gray_minmax | p90: 0.844 | max_minus_median: 0.788 | 0.635 |
| 2 | C_all_four_vs_healthy | gray_robust | p95: 0.775 | max_minus_median: 0.686 | 0.489 |

Across-image score ranks can change when each image uses a different range. In exact arithmetic, affine min–max preserves within-image relative-threshold membership; finite precision at a threshold can change ties. Clipping can alter tails and morphology.
