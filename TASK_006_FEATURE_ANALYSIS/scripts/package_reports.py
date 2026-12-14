"""Document, verify and package the independent exploratory analyses."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import PIL
from PIL import Image

from prepare_subset import MANIFESTS, OUT, REPORTS, RESULTS, read_csv, write_csv

REP = ("gray_raw", "gray_minmax", "gray_robust")
PRIMARY = {0: "hot_cell_vs_healthy", 2: "A_hotspot_vs_healthy"}


def md(name, title, body):
    (REPORTS / f"{name}.md").write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def table(columns, rows):
    border = "| " + " | ".join("---" for _ in columns) + " |"
    return "\n".join(["| " + " | ".join(columns) + " |", border] +
                     ["| " + " | ".join(str(value) for value in row) + " |" for row in rows])


def metric_line(row):
    return (f"{row['comparison']} — {row['representation']}/{row['feature']}; "
            + ", ".join(f"{key}={float(row[key]):.3f}" for key in ("f1","precision","recall","specificity","fpr","roc_auc","pr_auc"))
            + f"; TN/FP/FN/TP={row['tn']}/{row['fp']}/{row['fn']}/{row['tp']}")


def p(values):
    return (np.mean(values), *np.percentile(values, [50,95]))


def main():
    REPORTS.mkdir(exist_ok=True)
    best_rules, times, timings, summaries, normalize, mask_checks = [], [], [], [], [], []
    handoff = []
    computed = read_csv(RESULTS / "threshold_results.csv")
    rankings = read_csv(RESULTS / "feature_ranking.csv")
    triggers = read_csv(RESULTS / "fault_trigger_rates.csv")
    folds = read_csv(MANIFESTS / "cross_validation_folds.csv")
    dupes = read_csv(MANIFESTS / "duplicate_groups.csv")
    reserved = read_csv(MANIFESTS / "dataset_2_reserved_ids.csv")
    assert len(reserved) == 14000 and len({row["image_id"] for row in reserved}) == 14000
    for number, expected in ((0,5025),(2,6000)):
        dataset = str(number)
        manifest = read_csv(MANIFESTS / ("dataset_0_training_ids.csv" if number==0 else "dataset_2_exploratory_ids.csv"))
        mix = Counter(row["label"] for row in manifest)
        membership = {(row["image_id"],row["label"]) for row in manifest}
        assert len(manifest) == len(membership) == expected
        if number == 0:
            assert all(row["path"].startswith("dataset/New folder/PVF-10/PVF_10_Ori/train/") for row in manifest)
        else:
            assert not {row["image_id"] for row in reserved}.intersection(row["image_id"] for row in manifest)
            assert sum(row["previously_explored"]=="True" for row in manifest) == 60
        assignments = [row for row in folds if row["dataset"]==dataset]
        assert len(assignments)==expected and {(row["image_id"],row["label"]) for row in assignments}==membership
        lookup = {row["image_id"]: row["fold"] for row in assignments}
        groups = defaultdict(set)
        for row in assignments:
            groups[row["cv_group"]].add(row["fold"])
        assert set(lookup.values())==set("12345") and all(len(value)==1 for value in groups.values())
        for field in ("file_sha256", "pixel_sha256"):
            hashes = defaultdict(set)
            for row in dupes:
                if row["dataset"]==dataset and row["duplicate_type"]==field:
                    hashes[row["duplicate_key"]].add(lookup[row["image_id"]])
            assert all(len(value)==1 for value in hashes.values())
        integrity = read_csv(RESULTS / f"image_integrity_{number}.csv")
        checks = dict(total=expected, removed_padding=sum(int(row["foreground_pixels"])<int(row["total_pixels"]) for row in integrity),
                      empty=sum(row["mask_status"]=="EMPTY" for row in integrity), small=sum(row["mask_status"]=="SMALL" for row in integrity),
                      with_retained_dark=sum(int(row["retained_dark_pixels"])>0 for row in integrity))
        if number == 0:
            grouped = defaultdict(list)
            for row in integrity:
                grouped[row["source_key"]].append(row["image_id"])
            sizes = [dict(source_key=key, group_size=len(ids), fold=lookup[ids[0]]) for key,ids in sorted(grouped.items())]
            assert all(len({lookup[image_id] for image_id in ids}) == 1 for ids in grouped.values())
            write_csv(MANIFESTS/"dataset_0_source_group_sizes.csv",sizes[0].keys(),sizes)
            mask_checks = [f"Dataset 0 mask diagnostics: {checks}. A valid border-connected RGB (0,0,0) panel pixel can be dropped; the metadata do not provide a foreground ground truth.",
                           "Whole-crop sensitivity, computed on the same training TIFFs (all intensity units are display code values):"]
            rows = []
            for key in ("median","p99_minus_median","max_minus_median"):
                values = np.array([float(row[f"masked_minus_full_{key}"]) for row in integrity if row[f"masked_minus_full_{key}"]!=""])
                rows.append((key,f"{np.median(values):.3f}",f"{np.percentile(np.abs(values),95):.3f}",f"{(np.abs(values)>1e-7).mean():.1%}"))
            mask_checks.append(table(("Feature","Median change","P95 abs. change","Share changed"),rows))
            source = (f"{len(grouped):,} filename source keys, group size {min(len(v) for v in grouped.values())}–{max(len(v) for v in grouped.values())}; "
                      "TASK-004 found 396 source keys shared by the original train and formal test. That audit used filenames for the overlap and this study does not use test pixels.")
        else:
            source = "No reliable capture/source groups in the metadata. The 14,000 images with reserved IDs were not opened and are not a formal test split. All 60 TASK-004 samples are included in the exploratory subset."
        duplicate_summary = []
        for field in ("file_sha256", "pixel_sha256"):
            for_type = [row for row in dupes if row["dataset"]==dataset and row["duplicate_type"]==field]
            keys = {row["duplicate_key"] for row in for_type}
            conflicts = {row["duplicate_key"] for row in for_type if int(row["group_label_count"])>1}
            duplicate_summary.append(f"{field}: {len(keys)} groups, {len(for_type)} member records, {len(conflicts)} label-conflict groups")
        best_rows = []
        local_rules = [row for row in computed if row["dataset"]==dataset]
        for comparison in dict.fromkeys(row["comparison"] for row in local_rules):
            comparison_rules = [row for row in local_rules if row["comparison"]==comparison]
            for row in comparison_rules:
                tn,fp,fn,tp = (int(row[key]) for key in ("tn","fp","fn","tp"))
                assert fp+tn > 0 and tp+fn > 0 and abs(float(row["f1"])-2*tp/max(1,2*tp+fp+fn))<1e-12
                assert abs(float(row["fpr"])+float(row["specificity"])-1)<1e-12
            best_rows.append(max(comparison_rules,key=lambda row: float(row["f1"])))
        best_rules.extend(best_rows)
        best = next(row for row in best_rows if row["comparison"]==PRIMARY[number])
        baseline_table = [metric_line(row) for row in best_rows]
        local_ranks = [row for row in rankings if row["dataset"]==dataset and row["auc_oriented"] and
                       min(int(row["n_pos_defined"])/int(row["n_pos_total"]),int(row["n_neg_defined"])/int(row["n_neg_total"]))>=.95]
        top = [row for row in local_ranks if row["comparison"]==PRIMARY[number]][:5]
        descriptions = [f"{row['representation']}/{row['feature']} ({row['direction']}, AUC {float(row['auc_oriented']):.3f}, Cliff’s delta {float(row['cliffs_delta']):+.3f})" for row in top]
        pair_best = {}
        for row in local_ranks:
            if " vs " in row["comparison"]:
                pair_best.setdefault(row["comparison"],row)
        assert len(pair_best)==(8 if number==0 else 28)
        hardest = sorted(pair_best.values(),key=lambda row: float(row["auc_oriented"]))
        hard_lines = [f"{row['comparison']}: ceiling among screened features {float(row['auc_oriented']):.3f} "
                      f"({row['representation']}/{row['feature']})" for row in hardest]
        rates = sorted((row for row in triggers if all(row[key]==best[key] for key in ("dataset","comparison","representation","feature"))),
                       key=lambda row: -float(row["trigger_rate"]))
        rate_lines = [f"{row['fault_label']} {int(row['triggered'])}/{int(row['n'])} ({float(row['trigger_rate']):.1%})" for row in rates]
        norm_rows = []
        for chosen in best_rows:
            comparison = chosen["comparison"]
            for rep in REP:
                top_rep = next(row for row in local_ranks if row["comparison"]==comparison and row["representation"]==rep)
                feature = chosen["feature"]
                same = next(row for row in local_ranks if row["comparison"]==comparison and row["representation"]==rep and row["feature"]==feature)
                best_rep = max((row for row in local_rules if row["comparison"]==comparison and row["representation"]==rep),key=lambda row:float(row["f1"]))
                norm_rows.append((dataset,comparison,rep,f'{top_rep["feature"]}: {float(top_rep["auc_oriented"]):.3f}',
                                  f'{feature}: {float(same["auc_oriented"]):.3f}',f'{float(best_rep["f1"]):.3f}'))
        normalize.extend(norm_rows)
        time = read_csv(RESULTS / f"processing_times_{number}.csv")
        assert len(time) == expected
        times.extend(time)
        loading = np.array([float(row["loading_ms"]) for row in time])
        compute = np.array([float(row["feature_ms"]) for row in time])
        dims = Counter(f"{row['width']}×{row['height']}" for row in time)
        if number == 2:
            assert dims == {"24×40": 6000}
        dim_rows = sorted(dims.items(),key=lambda item: -item[1])
        timings.extend((dataset,part,*[f"{value:.3f}" for value in p(values)]) for part,values in
                       (("Read + decode",loading),("Feature computation",compute),("Sum per image",loading+compute)))
        figure_dir = OUT/"figures"/f"dataset_{number}"
        assert len(list(figure_dir.glob("*.png"))) == 12
        for path in figure_dir.glob("*.png"):
            with Image.open(path) as image:
                assert image.size == (1560,960)
                image.load()
        fold_counts = Counter(row["fold"] for row in assignments)
        body = [
            f"Analyzed {expected:,} images across {len(mix)} classes. {source}",
            table(("Original label","Analyzed"),sorted(mix.items())),
            f"{len(groups):,} connected fold groups; fold sizes: {dict(sorted(fold_counts.items()))}. " + "; ".join(duplicate_summary) + ".",
            "## Most discriminative primary features\n\n" + "\n".join(f"- {line}" for line in descriptions),
            "Rankings include features defined for ≥95% of each class here. Full rankings, undefined counts and ordinal overlap are in the CSV files.",
            "## Exploratory baselines\n\n" + "\n".join(f"- {line}" for line in baseline_table),
            "## Fault comparisons\n\nRanked by the smallest best oriented AUC across all screened features.\n\n" +
            "\n".join(f"- {line}" for line in hard_lines),
            "## Primary rule fault triggers\n\n" + "\n".join(f"- {line}" for line in rate_lines),
            "## Native image dimensions\n\n" + table(("Width × height","Images"),dim_rows)]
        md(f"DATASET_{number}_ANALYSIS",f"Dataset {number}: independent exploratory analysis","\n\n".join(body))
        summaries.append(f"Dataset {number} ({expected:,} images): {baseline_table[0]}. Leading marginal feature: {descriptions[0]}. "
                         f"Most difficult pairs: {'; '.join(hard_lines[:3])}.")
        handoff.append(f"Dataset {number} top features: {'; '.join(descriptions[:3])}.")
        handoff.extend(baseline_table)
        handoff.append(f"Hardest pairs: {'; '.join(hard_lines[:3])}. Primary rule highest fault triggers: {'; '.join(rate_lines[:3])}.")
        handoff.append("Primary normalization (raw/minmax/robust): best F1 " + "/".join(row[-1] for row in norm_rows[:3]) +
                       "; same-rule feature AUC " + "/".join(row[-2].rsplit(" ",1)[-1] for row in norm_rows[:3]) + ".")
        handoff.append(f"Timing (mean/median/p95 ms): read/decode {'/'.join(f'{x:.3f}' for x in p(loading))}; "
                       f"compute {'/'.join(f'{x:.3f}' for x in p(compute))}.")
    write_csv(RESULTS/"processing_times.csv",times[0].keys(),times)
    md("EXECUTIVE_SUMMARY","TASK-006: statistical features and classical hotspot feasibility","\n\n".join(summaries)+
       "\n\nThe rule can serve as a lightweight comparator against healthy reference labels. Trigger rates and class overlap show where it cannot establish hotspot specificity. The two datasets were handled independently and no deployment threshold was selected.")
    md("PREPROCESSING_ANALYSIS","Intensity representations and mask sensitivity","""PVF-10 retains source RGB for visualization and scalar per-channel statistics. Display luma is 0.299R + 0.587G + 0.114B. Pseudocolor luma may not preserve temperature ordering. Mask only RGB (0,0,0) regions that are 4-connected to the crop boundary; interior black and all nonzero dark pixels are retained. No dark-region label ground truth exists. SMALL flags foreground under 10% of pixels; EMPTY flags no foreground; undefined features remain blank.

Dataset 2 uses native full-frame 24×40 (width × height) grayscale with no analysis resize. Robust normalization uses per-image, foreground P2 and P98 in x'=clip((x−P2)/(P98−P2),0,1); min–max uses the same equation with min/max. Degenerate denominators give zero. CLAHE was not used: no available CLAHE implementation in the existing environment, and small native crops make local tiles a separate choice for study. Figure magnification is nearest-neighbor for display only.

""" + "\n\n".join(mask_checks) + "\n\n" +
       table(("Dataset","Comparison","Representation","Top feature / AUC","Matched rule feature / AUC","Best OOF F1"),normalize)+
       "\n\nAcross-image score ranks can change when each image uses a different range. In exact arithmetic, affine min–max preserves within-image relative-threshold membership; finite precision at a threshold can change ties. Clipping can alter tails and morphology.")
    md("FEATURE_DEFINITIONS","Feature definitions","""All intensity metrics describe display levels. Means, extrema, median and quantiles use the foreground; percentile interpolation is NumPy linear. Population SD is √mean((x−mean)²), IQR=P75−P25, skewness is mean(z³) and excess kurtosis mean(z⁴) with z=(x−mean)/SD; those moments are undefined at effectively zero SD. Contrast features subtract the foreground median from the max or P99.

Local peak features are max(all valid 3×3 or 5×5 window means) − foreground median; local contrast is the mean of the valid 3×3 population SDs. A window must be entirely inside the mask. Entropy is −Σ p log₂ p in 64 fixed-width bins over [0,255] raw or [0,1] normalized. Central-gradient magnitude is hypot(Iright−Ileft, Idown−Iup)/2, summarized by mean and max. Laplacian variance is the population variance of Ileft+Iright+Iup+Idown−4Icenter. All five stencil points must be valid; absence of windows/stencils yields blank.

For k=1,2,3, the bright mask is x>median+k·SD within foreground. Use 4-connected components. Bright ratio is bright pixels / foreground pixels. Component count is the number of components; largest area ratio is largest component / foreground pixels, and mean area is mean pixels per component. Compactness 4πA/P² uses the largest region and perimeter P in exposed pixel edges. Its mean x,y centroid is divided by width−1 and height−1. The component with the largest peak intensity supplies border distance: minimum 4-connected distance from any of its pixels to the foreground boundary, where boundary pixels have distance 0. Tied regions use first scan order. Empty bright masks yield zero count, ratio and largest ratio; mean area, compactness, location and distance are undefined.

Each class is summarized with n, defined n, mean, median, sample SD (n−1), quartiles and P5/P95. ROC-AUC estimates P(positive>negative)+½P(tie). Cliff's delta = 2·AUC−1; oriented AUC = max(AUC,1−AUC). Ordinal overlap = 1−|delta|, a rank similarity measure rather than a density-overlap coefficient. Spearman uses Pearson correlation of finite paired midranks. No significance tests were performed and no multiple-testing correction is implied; rankings are descriptive across many comparisons.""")
    md("CLASSICAL_BASELINE","Classical rule protocol","""Each dataset uses five internal folds (seed 42). PVF-10 connects matched filename source keys and file/pixel SHA-256 duplicate groups; Dataset 2 connects file/pixel duplicate groups and balances classes where source IDs are absent. A greedy assignment balances class and fold sizes; linked groups never cross folds. The original splits were untouched.

Each candidate uses one feature and threshold with higher or lower direction learned by maximizing positive-class F1 on four allowable folds against the healthy reference. The fifth fold is scored once. Candidate scores for ROC/PR are oriented ranks relative to the fold training distribution (midpoint empirical CDF). Undefined features predict negative and receive score −1. Reported ROC-AUC uses tied ranks and PR-AUC is the step average precision. Thresholds and per-fold results are in threshold_folds.csv. Other faults are scored only when held out; rates are trigger rates, not confirmed false positive rates.

Reported winners compare rules on the same exploratory folds. Their scores have selection optimism and are not estimates of selected model performance on independent data. No final threshold was selected.""")
    md("COMPUTATIONAL_COST","Workstation computational cost",
       f"Intel Core Ultra 7 265K; Windows; Python 3.12.13, NumPy {np.__version__}, Pillow {PIL.__version__}. Sequential native-image processing; filesystem cache state and scheduler not controlled. Loading includes file read and decode. Computation includes mask, normalization and selected representations, but excludes CSV writes, hashes and extra sensitivity checks. Repeat decode for illustrations is not timed. No Raspberry Pi benchmark or extrapolation.\n\n"+
       table(("Dataset","Phase","Mean ms","Median ms","P95 ms"),timings))
    md("LIMITATIONS","Limitations","""- These image labels are candidate/reference proxies, with no hotspot pixel annotations or physical temperature calibration. A bright crop can reflect rendering, non-hotspot faults or capture conditions.
- D0's source key is a filename-based proxy, not a full acquisition identifier. The original train/test source overlap threatens future evaluation even though formal test pixels were not opened. Near duplicates and capture links missed by filenames or exact hashes remain possible.
- D2 source grouping cannot be established reliably. Exact duplicate blocking does not rule out repeated or near-duplicate captures. The unaccessed reserved subset is not a formal independent test.
- Dataset class definitions, prevalence, image size and representations differ. AUC, PR and F1 cannot establish comparability or performance in deployment. Screened best features may benefit from sample selection; no confidence intervals or confirmatory claims are made.
- PVF-10 black mask may drop dark border points, retain nonblack padding, or miss true panel contours. Dataset 2 uses the native crop boundary only and not a verified panel boundary. Illustrations are selected examples, not counts or annotation.
- Timing covers CPU execution on this workstation. No CNN, YOLO or other ML model was trained, and no extra annotation was created.""")
    (OUT/"README.md").write_text("""# TASK-006 feature analysis

Run from the project root using existing Python 3.12 with NumPy and Pillow:

1. `python -B TASK_006_FEATURE_ANALYSIS/scripts/prepare_subset.py`
2. `python -B TASK_006_FEATURE_ANALYSIS/scripts/extract_features.py 0`
3. `python -B TASK_006_FEATURE_ANALYSIS/scripts/extract_features.py 2`
4. `python -B TASK_006_FEATURE_ANALYSIS/scripts/statistical_analysis.py`
5. `python -B TASK_006_FEATURE_ANALYSIS/scripts/classical_baseline.py`
6. `python -B TASK_006_FEATURE_ANALYSIS/scripts/generate_figures.py`
7. `python -B TASK_006_FEATURE_ANALYSIS/scripts/package_reports.py`

Dataset 2 membership is fixed using TASK-004 IDs and per-class largest-remainder quotas, proportional to 30%, with fixed seed 42. Dataset 0 uses only the predefined TIFF training folder. CSVs retain original labels, and dataset-specific per-image tables are separate. Blank entries are undefined or inapplicable. See reports/ for methodology and limitations.
""",encoding="utf-8")
    archive_groups = {
        "REPORTS": [OUT/"README.md", *REPORTS.glob("*.md"), *(OUT/"scripts").glob("*.py"), *MANIFESTS.glob("*.csv"),
                    *(path for path in RESULTS.iterdir() if path.name not in {"dataset_0_features.csv","dataset_2_features.csv"})],
        "FIGURES": list((OUT/"figures").glob("*/*.png")),
        "FEATURES": [RESULTS/f"dataset_{number}_features.csv" for number in (0,2)],
    }
    for category, paths in archive_groups.items():
        archive = OUT/f"TASK_006_{category}.zip"
        names = [path.relative_to(OUT).as_posix() for path in sorted(paths)]
        assert len(set(names)) == len(names)
        with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=6) as package:
            for name in names:
                package.write(OUT/name,name)
        assert archive.stat().st_size < 45_000_000
        with ZipFile(archive) as package:
            assert package.testzip() is None and package.namelist()==names
        print(f"{archive} | {archive.stat().st_size:,} bytes | verified")
    print("\n".join(handoff))


if __name__ == "__main__":
    main()
