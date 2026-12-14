"""Five internal folds; no final threshold and no fitted ML model."""
import json
from collections import defaultdict

import numpy as np

from extract_features import BASES
from prepare_subset import MANIFESTS, RESULTS, SEED, read_csv, write_csv
from statistical_analysis import auc, load, pairs, write

FOLDS = 5


def grouped_folds(number, ids, labels, integrity):
    parent = list(range(len(ids)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    duplicate_rows = []
    for field in ("file_sha256", "pixel_sha256", "source_key") if number == 0 else ("file_sha256", "pixel_sha256"):
        members = defaultdict(list)
        for index, row in enumerate(integrity):
            members[row[field]].append(index)
        for key, group in members.items():
            if len(group) < 2:
                continue
            leader = root(group[0])
            for index in group[1:]:
                parent[root(index)] = leader
            if field != "source_key":
                label_count = len({labels[index] for index in group})
                duplicate_rows.extend(dict(dataset=number, duplicate_type=field, duplicate_key=key, group_size=len(group),
                                           group_label_count=label_count, image_id=ids[index], label=labels[index]) for index in group)
    groups = defaultdict(list)
    for index in range(len(ids)):
        groups[root(index)].append(index)
    names, classes = np.unique(labels, return_inverse=True)
    totals = np.bincount(classes, minlength=len(names))
    fold_counts = np.zeros((FOLDS, len(names)))
    fold_members = np.zeros(FOLDS)
    assignment = np.full(len(ids), -1)
    group_keys = [""] * len(ids)
    rng = np.random.default_rng(SEED)
    batches = [(group, np.bincount(classes[group], minlength=len(names)), rng.random()) for group in groups.values()]
    batches.sort(key=lambda item: (-len(item[0]), -(item[1]/totals).max(), item[2]))
    for group, counts, _ in batches:
        incr = ((2 * fold_counts * counts + counts**2) / totals).sum(axis=1)
        incr += .2 * (2 * fold_members * len(group) + len(group)**2) / len(ids)
        fold = int(np.argmin(incr))
        fold_counts[fold] += counts
        fold_members[fold] += len(group)
        assignment[group] = fold
        for index in group:
            group_keys[index] = ids[group[0]]
    assert (fold_counts > 0).all() and (assignment >= 0).all()
    for group in groups.values():
        assert len(set(assignment[group])) == 1
    rows = [dict(dataset=number, image_id=image_id, label=labels[index], source_key=integrity[index]["source_key"],
                 cv_group=group_keys[index], fold=int(assignment[index]) + 1) for index, image_id in enumerate(ids)]
    return assignment, rows, duplicate_rows


def score_curve(positive, score):
    order = np.argsort(-score, kind="stable")
    positive, score = positive[order], score[order]
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score)-1]
    tp = np.r_[0, positive.cumsum()[ends]]
    fp = np.r_[0, ends+1] - tp
    return tp, fp, score[ends]


def fit(positive, values):
    keep = np.isfinite(values)
    best = (-1., 1, float("inf"))
    for sign in (1, -1):
        if not keep.any():
            continue
        tp, fp, sorted_thresholds = score_curve(positive[keep], sign * values[keep])
        thresholds = np.r_[np.inf, sorted_thresholds]
        fn = positive.sum() - tp
        f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        index = int(f1.argmax())
        if f1[index] > best[0]:
            best = float(f1[index]), sign, float(thresholds[index])
    return best


def metrics(pos, pred, score):
    tp, fp = int((pos & pred).sum()), int((~pos & pred).sum())
    tn, fn = int((~pos & ~pred).sum()), int((pos & ~pred).sum())
    curve_tp, curve_fp, _ = score_curve(pos, score)
    recall = curve_tp / (tp+fn)
    precision = curve_tp / np.maximum(1, curve_tp+curve_fp)
    precision[0] = 1
    value = dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=tp/max(1,tp+fp), recall=tp/(tp+fn),
                 f1=2*tp/max(1,2*tp+fp+fn), specificity=tn/(tn+fp), fpr=fp/(tn+fp),
                 roc_auc=auc(score[pos], score[~pos]), pr_auc=np.sum(np.diff(recall)*precision[1:]))
    return value, dict(fpr=(curve_fp/(fp+tn)).tolist(), recall=recall.tolist(), precision=precision.tolist())


def main():
    fold_rows, dup_rows, outcomes, thresholds, triggers, diffs = [], [], [], [], [], []
    curves = {}
    for number in (0, 2):
        ids, labels, data = load(number)
        integrity = read_csv(RESULTS / f"image_integrity_{number}.csv")
        assert [row["image_id"] for row in integrity] == ids
        assignment, memberships, duplicates = grouped_folds(number, ids, labels, integrity)
        fold_rows.extend(memberships)
        dup_rows.extend(duplicates)
        for comparison, positives, healthy in pairs(number, labels, primary=True):
            pos, neg = np.isin(labels, positives), labels == healthy
            reference = pos | neg
            best_f1, best_examples = -1, []
            for rep, columns in data.items():
                if rep.startswith("rgb"):
                    continue
                for feature in BASES:
                    values = columns[feature]
                    pred = np.zeros(len(ids), dtype=bool)
                    score = np.full(len(ids), -1.)
                    key = dict(dataset=number, comparison=comparison, representation=rep, feature=feature)
                    for index in range(FOLDS):
                        held = assignment == index
                        training = ~held & reference
                        train_f1, sign, threshold = fit(pos[training], values[training])
                        defined = np.isfinite(values)
                        predicted = held & defined
                        pred[predicted] = sign * values[predicted] >= threshold
                        ecdf = np.sort(sign * values[training & defined])
                        if len(ecdf):
                            oriented = sign * values[predicted]
                            score[predicted] = (np.searchsorted(ecdf, oriented, side="left") +
                                                np.searchsorted(ecdf, oriented, side="right")) / (2 * len(ecdf))
                        tested = held & reference
                        fold_metric, _ = metrics(pos[tested], pred[tested], score[tested])
                        thresholds.append(dict(**key, fold=index+1, sign=sign, oriented_threshold=threshold,
                                               training_f1=train_f1, n_training=int(training.sum()), **fold_metric))
                    row, curve = metrics(pos[reference], pred[reference], score[reference])
                    outcomes.append(dict(**key, n_undefined=int((reference & ~np.isfinite(values)).sum()), **row))
                    curves["|".join(map(str, key.values()))] = curve
                    other = sorted(set(labels) - {*positives, healthy})
                    for fault in other:
                        fault_mask = labels == fault
                        denominator, numerator = int(fault_mask.sum()), int((fault_mask & pred).sum())
                        triggers.append(dict(**key, fault_label=fault, n=denominator, triggered=numerator,
                                             trigger_rate=numerator/denominator))
                    if row["f1"] > best_f1:
                        best_f1 = row["f1"]
                        best_examples = []
                        for kind, mask, order_sign in (("missed candidate", pos & ~pred, 1),
                                                       ("healthy trigger", neg & pred, -1),
                                                       ("competing fault trigger", ~reference & pred, -1)):
                            indices = np.flatnonzero(mask)
                            order = np.lexsort((np.array(ids)[indices], order_sign * score[indices]))
                            best_examples.extend(dict(**key, image_id=ids[i], label=labels[i], example_type=kind,
                                                      held_fold=int(assignment[i])+1, oof_score=score[i]) for i in indices[order[:4]])
            diffs.extend(best_examples)
    for name, rows in (("threshold_results", outcomes), ("threshold_folds", thresholds),
                       ("fault_trigger_rates", triggers), ("difficult_examples", diffs)):
        write(name, rows)
    write_csv(MANIFESTS / "cross_validation_folds.csv", fold_rows[0].keys(), fold_rows)
    fields = ["dataset", "duplicate_type", "duplicate_key", "group_size", "group_label_count", "image_id", "label"]
    write_csv(MANIFESTS / "duplicate_groups.csv", fields, dup_rows)
    (RESULTS / "threshold_curves.json").write_text(json.dumps(curves, separators=(",", ":")), encoding="utf-8")
    print("Threshold rules, fold rows, duplicate membership:", len(outcomes), len(fold_rows), len(dup_rows), flush=True)


if __name__ == "__main__":
    main()
