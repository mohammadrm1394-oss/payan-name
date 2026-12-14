# TASK-006 feature analysis

Run from the project root using existing Python 3.12 with NumPy and Pillow:

1. `python -B TASK_006_FEATURE_ANALYSIS/scripts/prepare_subset.py`
2. `python -B TASK_006_FEATURE_ANALYSIS/scripts/extract_features.py 0`
3. `python -B TASK_006_FEATURE_ANALYSIS/scripts/extract_features.py 2`
4. `python -B TASK_006_FEATURE_ANALYSIS/scripts/statistical_analysis.py`
5. `python -B TASK_006_FEATURE_ANALYSIS/scripts/classical_baseline.py`
6. `python -B TASK_006_FEATURE_ANALYSIS/scripts/generate_figures.py`
7. `python -B TASK_006_FEATURE_ANALYSIS/scripts/package_reports.py`

Dataset 2 membership is fixed using TASK-004 IDs and per-class largest-remainder quotas, proportional to 30%, with fixed seed 42. Dataset 0 uses only the predefined TIFF training folder. CSVs retain original labels, and dataset-specific per-image tables are separate. Blank entries are undefined or inapplicable. See reports/ for methodology and limitations.
