"""Freeze dataset membership before reading any image bytes."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
SEED = 42
CLASSES = {
    "01bottom dirt": "bottom dirt", "02break": "break", "03Debris cover": "Debris cover",
    "04junction box heat": "junction box heat", "05hot cell": "hot cell", "06shadow": "shadow",
    "07short circuit panel": "short circuit panel", "08string short circuit": "string short circuit",
    "09substring open circuit": "substring open circuit", "10healthy panel": "healthy panel",
}
MANIFESTS = OUT / "manifests"
RESULTS = OUT / "results"
REPORTS = OUT / "reports"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def isolated_path(relative, expected_parent):
    path = (ROOT / relative).resolve(strict=True)
    if not path.is_relative_to(expected_parent.resolve()):
        raise ValueError(f"Unexpected image path: {relative}")
    return path


def main():
    train = ROOT / "dataset/New folder/PVF-10/PVF_10_Ori/train"
    held = {path.stem.casefold() for path in (train.parent / "test").glob("*/*") if path.is_file()}
    rows0 = []
    assert set(path.name for path in train.iterdir() if path.is_dir()) == set(CLASSES)
    for folder, label in CLASSES.items():
        for path in sorted((train / folder).glob("*")):
            if path.suffix.lower() not in {".tif", ".tiff"}:
                continue
            assert path.stem.casefold() not in held and path.resolve().is_relative_to(train.resolve())
            source, crop = path.stem.rsplit("_", 1)
            assert crop.isdigit()
            rows0.append(dict(image_id=path.stem, label=label, original_class=folder, source_key=source.casefold(),
                              path=path.relative_to(ROOT).as_posix()))
    assert len(rows0) == len({row["image_id"] for row in rows0}) == 5025
    write_csv(MANIFESTS / "dataset_0_training_ids.csv", rows0[0].keys(), rows0)

    folder = ROOT / "dataset/New folder (2)/InfraredSolarModules"
    metadata = json.loads((folder / "module_metadata.json").read_text(encoding="utf-8-sig"))
    previous = {row["relative_source_path"] for row in read_csv(ROOT / "TASK_004_DATASET_AUDIT/SAMPLE_MANIFEST.csv")
                if row["dataset"] == "2"}
    by_class = defaultdict(list)
    for key, values in metadata.items():
        path = folder / values["image_filepath"]
        relative = path.relative_to(ROOT).as_posix()
        assert path.resolve().is_relative_to((folder / "images").resolve())
        by_class[values["anomaly_class"]].append(dict(image_id=path.stem, metadata_id=key, label=values["anomaly_class"],
                                                      path=relative, previously_explored=relative in previous))
    assert sum(len(rows) for rows in by_class.values()) == 20000
    assert len({row["path"] for rows in by_class.values() for row in rows}) == 20000
    assert sum(row["previously_explored"] for rows in by_class.values() for row in rows) == len(previous) == 60
    quotas = {label: 3 * len(rows) // 10 for label, rows in by_class.items()}
    remainders = sorted(quotas, key=lambda label: (-(3 * len(by_class[label]) % 10), label))
    for label in remainders[:6000 - sum(quotas.values())]:
        quotas[label] += 1
    rng = random.Random(SEED)
    selected, reserved = [], []
    for label, rows in sorted(by_class.items()):
        must = [row for row in rows if row["previously_explored"]]
        pool = sorted((row for row in rows if not row["previously_explored"]), key=lambda row: row["path"])
        chosen = {row["path"] for row in must + rng.sample(pool, quotas[label] - len(must))}
        for row in sorted(rows, key=lambda row: int(row["image_id"])):
            (selected if row["path"] in chosen else reserved).append(row)
    assert (len(selected), len(reserved)) == (6000, 14000)
    assert not set(row["path"] for row in selected) & set(row["path"] for row in reserved)
    for suffix, rows in (("exploratory", selected), ("reserved", reserved)):
        write_csv(MANIFESTS / f"dataset_2_{suffix}_ids.csv", rows[0].keys(), rows)
    print("Frozen membership:", len(rows0), len(selected), len(reserved), dict(Counter(row["label"] for row in selected)), flush=True)


if __name__ == "__main__":
    main()
