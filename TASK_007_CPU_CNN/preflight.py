"""Freeze and verify TASK-006 inputs without reading any excluded images."""
import csv
import hashlib
import importlib.util
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import PIL

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SOURCE = ROOT / "TASK_006_FEATURE_ANALYSIS"
MANIFESTS = SOURCE / "manifests"
RESULTS = SOURCE / "results"
sys.path.insert(0, str(SOURCE / "scripts"))
from extract_features import image_and_representations, luma, mask_background, scalar_features
from prepare_subset import CLASSES

INPUTS = {
    "0": ("dataset_0_training_ids.csv", "dataset/New folder/PVF-10/PVF_10_Ori/train", 5025),
    "2": ("dataset_2_exploratory_ids.csv", "dataset/New folder (2)/InfraredSolarModules/images", 6000),
}
D2 = {"No-Anomaly": "Healthy", "Cell": "CellFamily", "Cell-Multi": "CellFamily",
      "Hot-Spot": "HotSpotFamily", "Hot-Spot-Multi": "HotSpotFamily",
      **dict.fromkeys(("Cracking", "Diode", "Diode-Multi", "Offline-Module",
                       "Shadowing", "Soiling", "Vegetation"), "OtherAnomaly")}
D0 = {label: {"healthy panel": "Healthy", "hot cell": "HotCell"}.get(label, "OtherFault")
      for label in CLASSES.values()}
BINARY = (
    ("0", "hot_cell_vs_healthy", ("hot cell",), "healthy panel", "max_local3_minus_median", 726),
    ("2", "A_hotspot_vs_healthy", ("Hot-Spot", "Hot-Spot-Multi"), "No-Anomaly", "max_local3_minus_median", 26),
    ("2", "B_cell_vs_healthy", ("Cell", "Cell-Multi"), "No-Anomaly", "max_minus_median", 652),
    ("2", "C_all_four_vs_healthy", ("Hot-Spot", "Hot-Spot-Multi", "Cell", "Cell-Multi"),
     "No-Anomaly", "max_minus_median", 753),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def keyed(records, columns, context):
    result = {}
    for row in records:
        key = tuple(row[column] for column in columns)
        require(all(key) and key not in result, f"{context}: blank or duplicate key {key!r}")
        result[key] = row
    return result


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def freeze():
    fold_rows = keyed(rows(MANIFESTS / "cross_validation_folds.csv"), ("dataset", "image_id"), "folds")
    duplicate_rows = keyed(rows(MANIFESTS / "duplicate_groups.csv"),
                           ("dataset", "duplicate_type", "duplicate_key", "image_id"), "duplicates")
    merged, raw_features, totals, links = {}, {}, {}, {}
    paths_seen = set()
    hashed_inputs = [MANIFESTS / "cross_validation_folds.csv", MANIFESTS / "duplicate_groups.csv",
                     RESULTS / "threshold_folds.csv", SOURCE / "scripts" / "extract_features.py",
                     SOURCE / "scripts" / "prepare_subset.py"]
    expected_duplicates = set()
    for dataset, (filename, prefix, expected) in INPUTS.items():
        manifest_path = MANIFESTS / filename
        integrity_path = RESULTS / f"image_integrity_{dataset}.csv"
        feature_path = RESULTS / f"dataset_{dataset}_features.csv"
        hashed_inputs.extend((manifest_path, integrity_path, feature_path))
        manifest = keyed(rows(manifest_path), ("image_id",), filename)
        integrity = keyed(rows(integrity_path), ("image_id",), integrity_path.name)
        features = keyed((row for row in rows(feature_path) if row["representation"] == "gray_raw"),
                         ("image_id",), feature_path.name)
        local_folds = {key[1:] for key in fold_rows if key[0] == dataset}
        require(len(manifest) == expected and manifest.keys() == integrity.keys() == features.keys() == local_folds,
                f"D{dataset}: count/ID mismatch")
        counts = defaultdict(Counter)
        source_folds, group_folds = defaultdict(set), defaultdict(set)
        original_labels = D0 if dataset == "0" else D2
        folder = ROOT / prefix
        for (image_id,), item in manifest.items():
            key = (dataset, image_id)
            fit = fold_rows[key]
            int_row, feat = integrity[image_id,], features[image_id,]
            label, source_key = item["label"], item.get("source_key", "")
            need = (label in original_labels and label == fit["label"] == int_row["label"] == feat["label"]
                    and source_key == fit["source_key"] == int_row["source_key"] and fit["cv_group"]
                    and fit["fold"] in {"1", "2", "3", "4", "5"})
            require(need, f"Inconsistent label or fold: {key}")
            rel = PurePosixPath(item["path"])
            if dataset == "0":
                parsed_source, _, crop = image_id.rpartition("_")
                require(source_key and parsed_source.casefold() == source_key and crop.isdigit()
                        and CLASSES.get(item["original_class"]) == label
                        and rel.parent.as_posix() == f"{prefix}/{item['original_class']}"
                        and rel.stem == image_id and rel.suffix.lower() in {".tif", ".tiff"}, f"Invalid D0 source path: {key}")
                source_folds[source_key].add(fit["fold"])
            else:
                require(not source_key and rel.as_posix() == f"{prefix}/{image_id}.jpg"
                        and item["metadata_id"] == image_id and image_id.isascii() and image_id.isdigit(),
                        f"Invalid D2 source path: {key}")
            requested = ROOT / rel
            resolved = requested.resolve(strict=True)
            require(resolved.is_file() and resolved.is_relative_to(folder.resolve(strict=True))
                    and resolved == requested and resolved not in paths_seen, f"Ambiguous path: {key}")
            paths_seen.add(resolved)
            group_folds[fit["cv_group"]].add(fit["fold"])
            counts[fit["fold"]][label] += 1
            merged[key] = dict(item, **{name: fit[name] for name in ("cv_group", "fold")},
                               mapped_label=original_labels[label])
            raw_features[key] = feat
        require(set(counts) == {"1", "2", "3", "4", "5"}
                and all(set(count) == original_labels.keys() for count in counts.values())
                and all(len(group) == 1 for group in (*source_folds.values(), *group_folds.values())),
                f"D{dataset}: incomplete class coverage or fold leakage")
        for field in ("file_sha256", "pixel_sha256"):
            groups = defaultdict(list)
            for (image_id,), row in integrity.items():
                digest = row[field]
                require(len(digest) == 64 and all(char in "0123456789abcdef" for char in digest), f"Invalid digest: {image_id}")
                groups[digest].append(image_id)
            links[dataset, field] = 0
            for digest, members in groups.items():
                if len(members) < 2:
                    continue
                fits = [fold_rows[dataset, member] for member in members]
                require(len({(fit["fold"], fit["cv_group"]) for fit in fits}) == 1,
                        f"D{dataset}: exact duplicate link crosses folds/groups")
                links[dataset, field] += 1
                for member in members:
                    duplicate_key = (dataset, field, digest, member)
                    expected_duplicates.add(duplicate_key)
                    row = duplicate_rows.get(duplicate_key, {})
                    require(row.get("label") == integrity[member,]["label"]
                            and row.get("group_size") == str(len(members))
                            and row.get("group_label_count") == str(len({fit["label"] for fit in fits})),
                            f"Duplicate metadata inconsistent: {duplicate_key}")
        totals[dataset] = {fold: {"n": count.total(), "original": count,
                                  "mapped": {mapped: sum(count[label] for label, value in original_labels.items()
                                                         if value == mapped) for mapped in sorted(set(original_labels.values()))}}
                           for fold, count in sorted(counts.items())}
    require(merged.keys() == fold_rows.keys() and expected_duplicates == duplicate_rows.keys(), "Unexpected fold or duplicate rows")
    left, right = (merged["2", image_id] for image_id in ("3915", "7027"))
    require((left["label"], right["label"]) == ("Cell-Multi", "Cracking")
            and (left["fold"], left["cv_group"]) == (right["fold"], right["cv_group"])
            and sum(key[-1] == "3915" and ("2", key[1], key[2], "7027") in expected_duplicates
                    for key in expected_duplicates if key[0] == "2") == 2, "Expected conflicting duplicate not intact")
    hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in hashed_inputs}
    audit = {"counts": totals, "input_sha256": hashes, "duplicate_groups": {"|".join(key): count for key, count in links.items()},
             "label_conflict": {"ids": ["3915", "7027"], "fold": left["fold"], "cv_group": left["cv_group"],
                                "labels": [left["label"], right["label"]], "retained": True,
                                "influence": "Same pixels get different targets in training folds containing both; both are evaluated together in their held-out fold."}}
    return merged, raw_features, audit


def decode_check(merged, features):
    selected = {}
    for key, row in merged.items():
        selected.setdefault((key[0], row["label"]), key)
    results = []
    for key in selected.values():
        dataset, image_id = key
        raw = image_and_representations(int(dataset), (ROOT / merged[key]["path"]).read_bytes())
        gray = luma(raw) if dataset == "0" else raw.astype(float)
        mask = mask_background(raw) if dataset == "0" else np.ones(gray.shape, dtype=bool)
        summary = {}
        scalar_features(gray[mask], summary)
        for field in ("mean", "median", "max", "p99", "max_minus_median"):
            expected = float(features[key][field])
            require(np.isclose(summary[field], expected, rtol=1e-8, atol=1e-8), f"Gray verification mismatch: {key}, {field}")
        results.append(dict(dataset=dataset, image_id=image_id, original_label=merged[key]["label"], native_hw=gray.shape))
    return results


def classical_check(merged, features):
    thresholds = keyed(rows(RESULTS / "threshold_folds.csv"),
                       ("dataset", "comparison", "representation", "feature", "fold"), "thresholds")
    output = {}
    for dataset, comparison, targets, healthy, feature, expected in BINARY:
        counts = Counter(dict(TP=0, TN=0, FP=0, FN=0))
        for (found, image_id), row in merged.items():
            if found != dataset or row["label"] not in (*targets, healthy):
                continue
            entry = thresholds[dataset, comparison, "gray_raw", feature, row["fold"]]
            value = features[found, image_id][feature]
            pred = bool(value) and np.isfinite(float(value)) and int(entry["sign"]) * float(value) >= float(entry["oriented_threshold"])
            truth = row["label"] in targets
            counts["TP" if pred and truth else "FP" if pred else "FN" if truth else "TN"] += 1
        require(counts["TP"] == expected, f"{comparison}: classical TP expected {expected}, got {counts['TP']}")
        output[comparison] = counts
    return output


if __name__ == "__main__":
    merged, features, audit = freeze()
    audit["matched_classical_confusion"] = classical_check(merged, features)
    audit["gray_raw_checks"] = decode_check(merged, features)
    audit["environment"] = {"python": sys.version, "executable": sys.executable, "numpy": np.__version__,
                            "pillow": PIL.__version__, "torch_found": importlib.util.find_spec("torch") is not None,
                            "platform": platform.platform()}
    save("preflight.json", audit)
    print("Preflight passed:", dict(Counter(key[0] for key in merged)), audit["matched_classical_confusion"],
          f"Decoded spot checks: {len(audit['gray_raw_checks'])}", f"Torch found: {audit['environment']['torch_found']}")
