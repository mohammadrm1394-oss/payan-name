"""Descriptive statistics and tie-aware separability."""
from itertools import combinations

import numpy as np

from extract_features import FEATURES, REPRESENTATIONS, STATS
from prepare_subset import RESULTS, read_csv, write_csv

HEALTHY = {0: "healthy panel", 2: "No-Anomaly"}
TARGETS = ("Hot-Spot", "Hot-Spot-Multi", "Cell", "Cell-Multi")


def load(number):
    rows = read_csv(RESULTS / f"dataset_{number}_features.csv")
    ids, labels, data = [], [], {}
    for rep in REPRESENTATIONS[number]:
        selected = [row for row in rows if row["representation"] == rep]
        selection_ids = [row["image_id"] for row in selected]
        if ids:
            assert ids == selection_ids and labels == [row["label"] for row in selected]
        else:
            ids, labels = selection_ids, [row["label"] for row in selected]
        data[rep] = {key: np.array([float(row[key]) if row[key] else np.nan for row in selected])
                     for key in (STATS if rep.startswith("rgb") else FEATURES)}
    return ids, np.array(labels), data


def pairs(number, labels, primary=False):
    healthy = HEALTHY[number]
    if number == 0:
        yield "hot_cell_vs_healthy", ("hot cell",), healthy
        if not primary:
            for neg in sorted(set(labels) - {"hot cell", healthy}):
                yield f"hot cell vs {neg}", ("hot cell",), neg
    else:
        yield "A_hotspot_vs_healthy", TARGETS[:2], healthy
        yield "B_cell_vs_healthy", TARGETS[2:], healthy
        yield "C_all_four_vs_healthy", TARGETS, healthy
        if not primary:
            for pos in TARGETS:
                for neg in sorted(set(labels) - {*TARGETS, healthy}):
                    yield f"{pos} vs {neg}", (pos,), neg


def rank(values):
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    edges = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1, len(values)]
    result = np.empty(len(values))
    result[order] = np.repeat((edges[:-1] + 1 + edges[1:]) / 2, np.diff(edges))
    return result


def auc(positive, negative):
    count = len(positive)
    if not count or not len(negative):
        return None
    return (rank(np.r_[positive, negative])[:count].sum() - count * (count + 1) / 2) / (count * len(negative))


def write(name, rows):
    assert rows
    write_csv(RESULTS / f"{name}.csv", list(rows[0]), rows)


def main():
    stats, ranking, corr = [], [], []
    for number in (0, 2):
        _, labels, data = load(number)
        classes = sorted(set(labels))
        for rep, columns in data.items():
            masks = {label: labels == label for label in classes}
            for key, values in columns.items():
                for label in classes:
                    group = values[masks[label] & np.isfinite(values)]
                    q05, q25, median, q75, q95 = np.percentile(group, [5, 25, 50, 75, 95]) if len(group) else [None] * 5
                    stats.append(dict(dataset=number, representation=rep, feature=key, label=label,
                                      n_total=int(masks[label].sum()), n_defined=len(group),
                                      mean=group.mean() if len(group) else None, median=median,
                                      std=group.std(ddof=1) if len(group) > 1 else None, q1=q25, q3=q75, p05=q05, p95=q95))
                for name, pos, neg in pairs(number, labels):
                    pos_mask, neg_mask = np.isin(labels, pos), masks[neg]
                    positive, negative = values[pos_mask & np.isfinite(values)], values[neg_mask & np.isfinite(values)]
                    score = auc(positive, negative)
                    ranking.append(dict(dataset=number, comparison=name, positive=" | ".join(pos), negative=neg,
                                        representation=rep, feature=key, n_pos_total=int(pos_mask.sum()),
                                        n_neg_total=int(neg_mask.sum()), n_pos_defined=len(positive), n_neg_defined=len(negative),
                                        pos_median=np.median(positive) if len(positive) else None,
                                        neg_median=np.median(negative) if len(negative) else None, auc_higher=score,
                                        direction=None if score is None else ("higher" if score > .5 else "lower" if score < .5 else "tie"),
                                        auc_oriented=max(score, 1-score) if score is not None else None,
                                        cliffs_delta=2*score-1 if score is not None else None,
                                        rank_overlap=1-abs(2*score-1) if score is not None else None))
            for first, second in combinations(columns, 2):
                left, right = columns[first], columns[second]
                keep = np.isfinite(left) & np.isfinite(right)
                rho = None
                if keep.sum() > 1:
                    left, right = rank(left[keep]), rank(right[keep])
                    if np.ptp(left) and np.ptp(right):
                        rho = np.corrcoef(left, right)[0, 1]
                corr.append(dict(dataset=number, representation=rep, feature_1=first, feature_2=second,
                                 n_defined=int(keep.sum()), spearman_rho=rho))
    ranking.sort(key=lambda row: (row["dataset"], row["comparison"], -(row["auc_oriented"] or 0)))
    for name, rows in (("class_statistics", stats), ("feature_ranking", ranking), ("feature_correlations", corr)):
        write(name, rows)
    print("Descriptive tables:", len(stats), len(ranking), len(corr), flush=True)


if __name__ == "__main__":
    main()
