"""Read-only source audit; writes deliverables under the designated output folder."""
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / "dataset"
NAMES = {
    0: "PVF-10", 1: "NOT AVAILABLE", 2: "InfraredSolarModules",
    3: "Photovoltaic System Thermal Images / PV_images_failures",
    4: "Paired thermography/electroluminescence module experiments",
    5: "Local aerial panel annotations (dataset_1 and dataset_2)",
    6: "TRSAI Roboflow YOLO export",
}
FOLDERS = {number: DATA / ("New folder" if number == 0 else f"New folder ({number})")
           for number in (0, 2, 3, 4, 5, 6)}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
UNKNOWN = "UNKNOWN"
LIMIT = 45_000_000
RNG_SEED = 42
PROVENANCE = {
    0: ("Local New Text Document.txt identifies the PVF-10 fine-grained UAV thermal dataset.",
        "PVF-10: A high-resolution unmanned aerial vehicle thermal infrared image dataset for fine-grained photovoltaic fault classification (local title).", UNKNOWN),
    2: ("Local 2020-02-14_InfraredSolarModules.zip and module_metadata.json.",
        "Related bundled paper: Drir, Mellit and Bettayeb, A Novel Ensemble CNN Framework With Weighted Feature Fusion for Fault Diagnosis of Photovoltaic Modules Using Thermography Images (2025).",
        UNKNOWN),
    3: ("Mendeley Data V2 DOI 10.17632/82vzccxb6y.2, cited in bundled paper; identity supported by folder naming and content layout, not checksum-verified against publisher.",
        "Related bundled paper: Prajapati et al., Detection and Identification of faults in a PV Module using CNN based Algorithm.",
        UNKNOWN),
    4: ("Original upstream source UNKNOWN; experiments.csv links module IDs to image files and electrical values.", UNKNOWN, UNKNOWN),
    5: ("Local archive.zip and project documentation; original institutional provenance UNKNOWN.", UNKNOWN, UNKNOWN),
    6: ("Local README.dataset.txt, README.roboflow.txt, data.yaml and two original Roboflow export ZIPs; dataset slug trsai/trsai.",
        UNKNOWN, "CC BY 4.0 as declared in the included Roboflow documentation"),
}
ANNOTATION = {
    0: ("Image-level class directories", "No standalone box or mask annotations found", "10healthy panel", "05hot cell (train); 09hot cell (test)", "Severity, multilabel and repairability UNKNOWN"),
    2: ("Image-level JSON anomaly_class", "Single categorical value per record; no geometry", "No-Anomaly", "Hot-Spot; Hot-Spot-Multi", "Multi in a class name is not a multi-label schema; severity UNKNOWN"),
    3: ("Environmental CSVs, not visible image fault annotations", "No local image-to-fault or bounding-box manifest found", UNKNOWN, UNKNOWN, "Paper's proposed fault classes are not annotations in this local copy"),
    4: ("CSV links paired IR/EL images and electrical measurements by module ID", "Open/short circuit are measurement conditions; no box or mask labels found", UNKNOWN, UNKNOWN, "Electrical measurements are not class or severity labels"),
    5: ("Original instance JSON plus single-class YOLO TXT for dataset_1", "JSON corner quadrilaterals, center and defected_module flag; YOLO panel boxes", "defected_module=false (module flag, not validated health ground truth)", UNKNOWN, "Generic boolean flag, not hotspot type/severity. No pixel masks found."),
    6: ("Instance-level YOLO segmentation TXT", "Single PV class; normalized polygon vertices on inspected training files; no standalone raster masks", UNKNOWN, UNKNOWN, "Dataset title does not establish hotspot or bird-dropping labels; severity UNKNOWN"),
}
COMPARABILITY = {
    0: "Variable-size RGB TIFF panel crops; 110x60 and 112x112 derivatives must stay with their original IDs.",
    2: "Low-resolution 24x40 grayscale module crops; class taxonomy is not one-to-one with PVF-10.",
    3: "Aerial full scenes at several dates/positions; weather measurements do not label individual panels.",
    4: "Paired module-scale IR under two test conditions and EL; group by module, and keep EL distinct from IR.",
    5: "Aerial scenes, two archive subsets; panel boxes/polygons are not hotspot boxes.",
    6: "Processed 640x640 exports; original source IDs, grayscale, exposure, rotation and stretch can confound evaluation.",
}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def images(folder):
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS)


def direct_images(folder):
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def select(paths, count):
    candidates = sorted(set(paths))
    return sorted(random.Random(RNG_SEED).sample(candidates, min(count, len(candidates))))


def write_csv(name, columns, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def write_text(name, value):
    (OUT / name).write_text(value.rstrip() + "\n", encoding="utf-8")


def source_id(name):
    return name.casefold().split(".rf.", 1)[0]


def capture_id(path):
    return path.stem.rsplit("_", 1)[0].casefold()


def class_name(path):
    return re.sub(r"^\d+", "", path.parent.name).casefold()


def archive_inventory(path):
    with ZipFile(path) as archive:
        return [item.filename for item in archive.infolist() if not item.is_dir()]


def sequence_from_group(paths, length, pattern):
    runs = []
    for path in sorted(paths):
        match = re.fullmatch(pattern, path.stem)
        if not match:
            continue
        index = int(match.group(1))
        if not runs or index != runs[-1][-1][0] + 1:
            runs.append([])
        runs[-1].append((index, path))
    eligible = [run for run in runs if len(run) >= length]
    if not eligible:
        return []
    run = random.Random(RNG_SEED).choice(eligible)
    start = random.Random(RNG_SEED).randrange(len(run) - length + 1)
    return [path for _, path in run[start:start + length]]


def inspect_properties(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        exif = image.getexif()
        exif_detail = exif.get_ifd(34665) if 34665 in exif else {}
        timestamp = exif_detail.get(36867) or exif.get(306) or ""
        make = str(exif.get(271, "")).strip("\x00 ")
        model = str(exif.get(272, "")).strip("\x00 ")
        recognized_segment = any(
            key == "APP1" and value.startswith(b"FLIR\x00")
            for key, value in getattr(image, "applist", ())
        )
        fff = any(
            key == "APP1" and value.startswith(b"FLIR\x00") and b"FFF\x00" in value[:128]
            for key, value in getattr(image, "applist", ())
        )
        bits = getattr(image, "tag_v2", {}).get(258)
        if bits is None and image.format == "PNG":
            with path.open("rb") as stream:
                bits = stream.read(25)[24]
        if bits is None and image.format == "JPEG":
            bits = getattr(image, "bits", None)
        if bits is None:
            bits = UNKNOWN
        profile = "grayscale encoding" if image.mode in ("1", "L", "I", "I;16") else "RGB/color encoding; palette interpretation separate"
        values = (image.format, image.width, image.height, image.mode, len(image.getbands()), str(bits),
                  profile, bool(image.info.get("exif")), make or UNKNOWN, model or UNKNOWN,
                  bool(timestamp), recognized_segment, fff, bool(image.info.get("xmp")),
                  bool(getattr(image, "tag_v2", {}).get(42112)))
        image.load()
    return values


def run():
    pvf = FOLDERS[0] / "PVF-10"
    original = pvf / "PVF_10_Ori"
    ir = FOLDERS[2] / "InfraredSolarModules"
    scenes = FOLDERS[3] / "PV_images_failures"
    local = FOLDERS[5] / "dataset_1"
    local2 = FOLDERS[5] / "dataset_2"
    tr = next(path for path in FOLDERS[6].iterdir() if path.is_dir())
    by_class = []
    quality = defaultdict(list)
    annotation_counts = defaultdict(Counter)
    image_rows = []
    manifest = []
    compare = []
    source_docs = defaultdict(set)
    extras = defaultdict(dict)
    picked = defaultdict(dict)
    permitted = defaultdict(dict)
    heldout = defaultdict(set)
    logical_counts = {0: 5579, 1: 0, 2: 20000, 3: 277, 4: 33, 5: 137, 6: 1260}
    split_summary = {
        0: "Original TIFF: train=5025; test=554; no validation. Derivatives and aux in report.",
        1: "NOT AVAILABLE", 2: "No folder split; exploratory only",
        3: "No split; seven date groups", 4: "No split; group by module ID",
        5: "dataset_1 train=84, val=24, test=12; dataset_2 unsplit (17)",
        6: "Extracted merged files train=1048, valid=140, test=72; ZIP v1=304/70/36, v2=744/70/36",
    }

    def permit(number, path, scope):
        if path.stem.casefold() in heldout[number] or (number == 6 and source_id(path.name) in heldout[number]):
            raise ValueError(f"Held-out ID cannot be opened: {path.name}")
        permitted[number][path] = scope

    def pick(number, path, scope, group, purpose):
        permit(number, path, scope)
        if path not in picked[number]:
            picked[number][path] = [scope, group, purpose, set()]
        else:
            picked[number][path][2] += ";" + purpose
        return picked[number][path][3]

    def classes(number, split, representation, members, unit, note):
        for label, count in sorted(Counter(members).items()):
            by_class.append((number, split, representation, label, count, unit, note))

    train0, test0 = (images(original / split) for split in ("train", "test"))
    ids0 = {path.stem.casefold() for path in test0}
    for variant in sorted(path for path in pvf.iterdir() if path.is_dir()):
        for split in ("train", "test", "g_test"):
            location = variant / split
            if not location.is_dir():
                continue
            paths = images(location)
            classes(0, split, variant.name, [path.parent.name for path in paths], "image files", "Directory labels only; class prefixes vary across splits.")
            if split != "train":
                ids0.update(path.stem.casefold() for path in paths)
    heldout[0] = ids0
    captures0 = {capture_id(path) for path in test0}
    quality[0].append(f"Original capture keys spanning train and test: {len(captures0 & {capture_id(path) for path in train0})}. A key is the filename without the final crop index; this is a grouping clue, not proof of physical overlap.")
    quality[0].append(f"Original train/test stem intersection: {len({path.stem.casefold() for path in train0} & {path.stem.casefold() for path in test0})}.")
    for split in ("train", "test"):
        member_sets = {variant.name: {path.stem.casefold() for path in images(variant / split)}
                       for variant in sorted(pvf.iterdir()) if (variant / split).is_dir()}
        quality[0].append(f"{split} unique stems by representation: " + "; ".join(f"{key}={len(value)}" for key, value in member_sets.items()) +
                          "; per-derivative intersection with original TIFF: " + "; ".join(f"{key}={len(value & member_sets[original.name])}" for key, value in member_sets.items() if key != original.name))
    for path in train0:
        if path.stem.casefold() not in ids0:
            permit(0, path, "train/original TIFF")
    for variant in (pvf / "PVF_10_110x60", pvf / "PVF_10_112x112"):
        for path in images(variant / "train"):
            if path.stem.casefold() not in ids0:
                permit(0, path, "train/derived " + variant.name)
    for label in sorted({class_name(path) for path in train0}):
        candidates = [path for path in train0 if class_name(path) == label and path.stem.casefold() not in ids0]
        independent = [path for path in candidates if capture_id(path) not in captures0]
        for path in select(independent or candidates, 5):
            pick(0, path, "train/original TIFF", path.parent.name, "class sample")
    source_docs[0].add(FOLDERS[0] / "New Text Document.txt")

    meta_path = ir / "module_metadata.json"
    metadata = read_json(meta_path)
    records = defaultdict(list)
    referenced = set()
    missing_ir = []
    for key, record in metadata.items():
        path = (ir / record["image_filepath"]).resolve()
        if not path.is_relative_to(ir.resolve()):
            raise ValueError("Metadata path leaves dataset root")
        referenced.add(path)
        if not path.is_file():
            missing_ir.append(key)
        records[record["anomaly_class"]].append((key, path, record))
    classes(2, "unsplit", "module_metadata.json", [entry["anomaly_class"] for entry in metadata.values()], "metadata records", "Publisher class strings from local metadata.")
    quality[2].append(f"Missing referenced images: {len(missing_ir)}; orphan image files: {len(set(images(ir / 'images')) - referenced)}; repeated image references: {len(metadata) - len(referenced)}.")
    chosen_metadata = {}
    for label, entries in sorted(records.items()):
        mapping = {path: (key, record) for key, path, record in entries if path.is_file()}
        for path in select(mapping, 5):
            annotation = "annotations/module_metadata.selected.json"
            key, record = mapping[path]
            chosen_metadata[key] = record
            pick(2, path, "exploratory/unsplit", label, "class sample").add(annotation)
    extras[2]["annotations/module_metadata.selected.json"] = json.dumps(chosen_metadata, indent=2)

    for date_dir in sorted(scenes.iterdir()):
        for position in sorted(path for path in (date_dir / "Images").iterdir() if path.is_dir()):
            for path in select(images(position), 1):
                if len(picked[3]) < 4:
                    pick(3, path, "exploratory/unsplit", f"{date_dir.name}/{position.name}", "scene sample")
    choices3 = []
    for folder in sorted({path.parent for path in images(scenes)}):
        found = sequence_from_group(direct_images(folder), 6, r"DJI_(\d+)")
        if found:
            choices3.append(found)
    if choices3:
        for path in random.Random(RNG_SEED).choice(choices3):
            pick(3, path, "exploratory/unsplit", path.parent.parent.parent.name + "/" + path.parent.name,
                 "consecutive filename sequence; timing unverified")
    for path, item in picked[3].items():
        item[3].update(relative(csv_path) for csv_path in path.parent.parent.parent.rglob("*.csv"))
    quality[3].append("Seven dated groups and numbered DJI files; repeated basenames across folders are not globally unique IDs. Date/position holdout is possible but group independence requires verification.")
    quality[3].append("Exact cross-session duplicates tested only on exploratory samples. Weather CSVs accompany sampled dates; they provide no per-image fault labels.")

    experiment = FOLDERS[4] / "experiments.csv"
    selected_modules = []
    all_referenced = set()
    with experiment.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    import io
    selected_indices = random.Random(RNG_SEED).sample(range(len(rows)), min(5, len(rows)))
    for index, row in enumerate(rows):
        for column, condition in (("IR_oc_path", "Open_circuited"), ("IR_sc_path", "Short_circuited"), ("EL_path", "Eletroluminescence")):
            path = FOLDERS[4] / row[column]
            all_referenced.add(path)
            by_class.append((4, "unsplit", "experiments.csv", condition, 1, "modality/condition record", "Not a fault class"))
            if index in selected_indices and path.is_file():
                pick(4, path, "exploratory/unsplit", f"module {row['Module id']}: {condition}",
                     "paired modality/condition").add("annotations/experiments.selected.csv")
        if index in selected_indices:
            selected_modules.append(row)
    selected_csv = io.StringIO(newline="")
    csv_writer = csv.DictWriter(selected_csv, fieldnames=columns)
    csv_writer.writeheader()
    csv_writer.writerows(selected_modules)
    extras[4]["annotations/experiments.selected.csv"] = selected_csv.getvalue()
    quality[4].append(f"Module rows: {len(rows)}; missing path references: {sum(not path.is_file() for path in all_referenced)}; unmatched image files: {len(set(images(FOLDERS[4])) - all_referenced)}.")

    train5 = direct_images(local / "output/images/train")
    heldout[5] = {path.stem.casefold() for split in ("val", "test") for path in direct_images(local / "output/images" / split)}
    for path in train5:
        permit(5, path, "dataset_1/train")
    for path in select(direct_images(local2 / "images"), 8):
        permit(5, path, "dataset_2/exploratory/unsplit")
    for subset in (local, local2):
        raw_ids = {path.stem.casefold() for path in direct_images(subset / "images")}
        annotation_ids = {path.stem.casefold() for path in (subset / "annotations").glob("*.json")}
        quality[5].append(f"{subset.name} originals: missing JSON={len(raw_ids - annotation_ids)}, orphan JSON={len(annotation_ids - raw_ids)} (filenames only).")
    for split in ("train", "val", "test"):
        photo_ids = {path.stem.casefold() for path in direct_images(local / "output/images" / split)}
        label_ids = {path.stem.casefold() for path in (local / "output/labels" / split).glob("*.txt")}
        quality[5].append(f"{split}: images={len(photo_ids)} and YOLO TXT={len(label_ids)}; missing={len(photo_ids - label_ids)}; orphan={len(label_ids - photo_ids)} (filenames only).")
    quality[5].append("TASK-001B: 58/119 consecutive IDs cross splits; all 24 validation and 12 test IDs fall within ±2 of a train ID. No pixels or held-out labels used in either calculation.")

    exports = {}
    for archive_path in sorted(tr.glob("*.zip")):
        names = archive_inventory(archive_path)
        exports[archive_path.name] = {split: {Path(name).name for name in names if name.startswith(f"{split}/images/") and Path(name).suffix.lower() in EXTENSIONS} for split in ("train", "valid", "test")}
        with ZipFile(archive_path) as archive:
            for name in ("data.yaml", "README.dataset.txt", "README.roboflow.txt"):
                if name in names:
                    extras[6][f"docs/{archive_path.name}/{name}"] = archive.read(name).decode("utf-8-sig")
    names6 = {split: {path.name for path in direct_images(tr / split / "images")} for split in ("train", "valid", "test")}
    heldout[6] = {source_id(name) for split in ("valid", "test") for name in names6[split]}
    heldout[6].update(source_id(name) for export in exports.values() for split in ("valid", "test") for name in export[split])
    for split in names6:
        image_names = names6[split]
        labels = {path.stem for path in (tr / split / "labels").glob("*.txt")}
        quality[6].append(f"{split}: images={len(image_names)}, labels={len(labels)}, source filename keys={len({source_id(name) for name in image_names})}; missing labels={len({Path(name).stem for name in image_names} - labels)}, orphan labels={len(labels - {Path(name).stem for name in image_names})}.")
    for left, right in combinations(names6, 2):
        common = {source_id(name) for name in names6[left]} & {source_id(name) for name in names6[right]}
        quality[6].append(f"Extracted {left}/{right} shared source filename keys: {len(common)}.")
    if len(exports) == 2:
        first, second = exports.values()
        quality[6].append("Original export source-key overlap by split: " + ", ".join(
            f"{split}={len({source_id(name) for name in first[split]} & {source_id(name) for name in second[split]})}" for split in names6))
    quality[6].append("The extracted tree combines 410 v1 and 850 v2 file entries. Root README is v1-specific. Filenames represent derivatives, not 1,260 independent captures.")
    by_source = defaultdict(list)
    for path in direct_images(tr / "train/images"):
        if source_id(path.name) not in heldout[6]:
            permit(6, path, "train/merged export")
            label_path = tr / "train/labels" / (path.stem + ".txt")
            if label_path.is_file():
                by_source[source_id(path.name)].append(path)
    keys = sorted(by_source)
    for key in random.Random(RNG_SEED).sample(keys, min(10, len(keys))):
        path = sorted(by_source[key])[0]
        label_path = tr / "train/labels" / (path.stem + ".txt")
        pick(6, path, "train/merged export", "PV", "one variant per source key").add(relative(label_path))
    source_docs[6].update(path for path in tr.iterdir() if path.is_file() and path.suffix in (".txt", ".yaml"))

    duplicate_index = defaultdict(list)
    for number, paths in sorted(permitted.items()):
        stats = Counter()
        errors = []
        for path, scope in sorted(paths.items()):
            try:
                stats[(scope, *inspect_properties(path))] += 1
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                duplicate_index[digest].append((number, path))
            except (OSError, ValueError, SyntaxError) as exc:
                errors.append(f"{relative(path)}: {type(exc).__name__}")
        for properties, count in sorted(stats.items(), key=lambda item: str(item[0])):
            image_rows.append((number, *properties, count))
        quality[number].append(f"Permitted readability and SHA-256 checks: {len(paths)} images; decoder/verification errors: {len(errors)}." +
                               (" " + "; ".join(errors) if errors else ""))

    for path, scope in sorted(permitted[5].items()):
        subset = local2 if scope.startswith("dataset_2") else local
        annotation_path = subset / "annotations" / (path.stem + ".json")
        if not annotation_path.is_file():
            continue
        instances = read_json(annotation_path)["instances"]
        for instance in instances:
            value = instance.get("defected_module")
            label = "defected_module=" + (str(value).lower() if isinstance(value, bool) else UNKNOWN)
            annotation_counts[(5, scope, "JSON")][label] += 1
        if subset == local:
            label_path = local / "output/labels/train" / (path.stem + ".txt")
            if label_path.is_file():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        annotation_counts[(5, scope, "YOLO TXT")][line.split()[0]] += 1
    for path in permitted[6]:
        label_path = tr / "train/labels" / (path.stem + ".txt")
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    fields = line.split()
                    coordinates = [float(value) for value in fields[1:]]
                    normalized = all(0 <= value <= 1 for value in coordinates)
                    if fields[0] == "0" and normalized and len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                        key = "PV (0): polygon"
                    elif fields[0] == "0" and normalized and len(coordinates) == 4:
                        key = "PV (0): box"
                    else:
                        key = "UNEXPECTED_ROW"
                    annotation_counts[(6, "train/eligible", "YOLO TXT")][key] += 1
    for (number, scope, representation), counts in sorted(annotation_counts.items()):
        for label, count in sorted(counts.items()):
            by_class.append((number, scope, representation, label, count, "instances", "Permitted scope only; no held-out annotation content read."))
    for number in (1, 3, 4):
        by_class.append((number, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, "fault classes", "Unspecified or not available; modality is not a fault label."))
    distribution = Counter()
    for number, split, representation, label, count, unit, note in by_class:
        if isinstance(count, int):
            distribution[(number, split, representation, label, unit, note)] += count
    by_class = [row for row in by_class if not isinstance(row[4], int)] + [
        (number, split, representation, label, count, unit, note)
        for (number, split, representation, label, unit, note), count in distribution.items()
    ]

    duplicate_groups = [group for group in duplicate_index.values() if len(group) > 1]
    for number in FOLDERS:
        relevant = [group for group in duplicate_groups if any(owner == number for owner, _ in group)]
        within = [group for group in relevant if sum(owner == number for owner, _ in group) > 1]
        cross = [group for group in relevant if len({owner for owner, _ in group}) > 1]
        quality[number].append(f"Exact SHA-256 duplicate groups in allowed scan: within dataset={len(within)}, cross dataset={len(cross)}. Near-duplicates and unsampled or held-out content equality UNKNOWN.")
        for group in (within + cross)[:3]:
            quality[number].append("Example duplicate group: " + " | ".join(relative(path) for _, path in group[:4]))

    quality[0].append("Class names encode neither verified repairability nor region coordinates. Filename capture groups are not site IDs.")
    quality[2].append("No local predefined evaluation split or verified acquisition group map. Sampled IDs must be excluded from untouched final evaluation.")
    quality[6].append(f"Training files excluded from content checks by held-out source keys: {len(names6['train']) - len(permitted[6])}. Training augmentation may change the thermal intensity distribution.")
    for number, folder in sorted(FOLDERS.items()):
        flat = [path for path in folder.rglob("*") if path.is_file()]
        data_files = [path for path in flat if "transfer_parts" not in path.relative_to(folder).parts and "__MACOSX" not in path.relative_to(folder).parts]
        ext = Counter(path.suffix.lower() or "(none)" for path in data_files)
        inventory_count = sum(ext[suffix] for suffix in EXTENSIONS)
        if number == 0:
            logical_counts[number] = len(train0) + len(test0)
        elif number == 2:
            logical_counts[number] = len(images(ir / "images"))
        elif number in (3, 4, 6):
            logical_counts[number] = len(images(scenes)) if number == 3 else (len(images(folder)) if number == 4 else sum(map(len, names6.values())))
        else:
            logical_counts[number] = len(direct_images(local / "images")) + len(direct_images(local2 / "images"))
        if number == 0:
            annotations = "0 standalone; class folders"
        elif number == 2:
            annotations = f"1 JSON; {len(metadata)} records"
        elif number in (3, 4):
            annotations = f"0 image-fault labels; {ext['.csv']} companion CSV"
        elif number == 5:
            annotations = f"{ext['.json']} original JSON; {ext['.txt']} YOLO TXT, including copies"
        else:
            annotations = f"{sum(len(list((tr / split / 'labels').glob('*.txt'))) for split in names6)} YOLO TXT; 2 README TXT"
        docs = "; ".join(relative(path) for path in sorted(data_files) if path.name.lower().startswith(("readme", "license")) or path.suffix.lower() == ".pdf" or path.name in ("data.yaml", "New Text Document.txt", "experiments.csv"))
        compare.append((number, NAMES[number], "AVAILABLE", relative(folder), logical_counts[number], inventory_count,
                        sum(path.stat().st_size for path in flat), sum(path.stat().st_size for path in data_files),
                        sum(ext[suffix] for suffix in (".mp4", ".avi", ".mov", ".mkv")), annotations, split_summary[number],
                        "; ".join(path.name for path in sorted(folder.iterdir()) if path.is_dir()),
                        json.dumps(dict(sorted(ext.items()))), *PROVENANCE[number], docs or UNKNOWN, COMPARABILITY[number]))
    compare.append((1, NAMES[1], "NOT AVAILABLE", UNKNOWN, 0, 0, 0, 0, 0, UNKNOWN, "NOT AVAILABLE", UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN))
    compare.sort()
    sample_dir = OUT / "samples"
    sample_dir.mkdir(exist_ok=True)
    for number in (0, 2, 3, 4, 6):
        archive_path = sample_dir / f"Dataset_{number}_Samples.zip"
        allowed = set(picked[number])
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for path in sorted(allowed):
                scope, group, purpose, associated = picked[number][path]
                assert path in permitted[number] and not re.search(r"/(test|val|valid|g_test)/", relative(path), re.I)
                archive.write(path, relative(path))
                for entry in sorted(associated):
                    if entry.startswith("dataset/") and entry not in archive.namelist():
                        archive.write(ROOT / entry, entry)
                manifest.append((number, archive_path.name, relative(path), path.stem,
                                 scope, scope.startswith("exploratory"), group, purpose, ";".join(sorted(associated)),
                                 hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size, RNG_SEED))
            for path in sorted(source_docs[number]):
                archive.write(path, relative(path))
            for name, value in sorted(extras[number].items()):
                archive.writestr(name, value)
            pack_manifest = io.StringIO(newline="")
            writer = csv.writer(pack_manifest)
            writer.writerow(MANIFEST_HEADER)
            writer.writerows(row for row in manifest if row[0] == number)
            archive.writestr("SAMPLE_MANIFEST.csv", pack_manifest.getvalue())
        if archive_path.stat().st_size >= LIMIT:
            raise ValueError(f"Archive exceeds size budget: {archive_path}")
        with ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            for row in manifest:
                if row[0] == number:
                    assert hashlib.sha256(archive.read(row[2])).hexdigest() == row[9]

    write_csv("DATASET_COMPARISON.csv", COMPARISON_HEADER, compare)
    write_csv("CLASS_DISTRIBUTION.csv", ("dataset", "split", "representation", "original_label_or_condition", "count", "unit", "notes"), sorted(by_class, key=lambda row: (row[0], row[1], row[2], row[3])))
    write_csv("IMAGE_PROPERTIES.csv", PROPERTY_HEADER, image_rows)
    write_csv("ANNOTATION_SUMMARY.csv", ("dataset", "annotation", "geometry_and_scope", "healthy_label", "explicit_hotspot_label", "severity_and_multilabel"), [(number, *ANNOTATION.get(number, (UNKNOWN,) * 5)) for number in range(7)])
    write_csv("SAMPLE_MANIFEST.csv", MANIFEST_HEADER, manifest)
    write_csv("RESEARCH_SUITABILITY.csv", ("dataset", "code", "workload", "rating", "evidence"), suitability())
    generate_reports(compare, by_class, image_rows, quality, manifest, pvf)
    reports_path = ROOT / "TASK_004_REPORTS.zip"
    with ZipFile(reports_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.suffix in (".md", ".csv", ".py"):
                archive.write(path, path.name)
    if reports_path.stat().st_size >= LIMIT:
        raise ValueError("Reports ZIP exceeds size budget")
    with ZipFile(reports_path) as archive:
        assert archive.testzip() is None and not any(name.endswith(".zip") for name in archive.namelist())


MANIFEST_HEADER = ("dataset", "archive", "relative_source_path", "image_id", "scope", "exclude_from_untouched_final_evaluation",
                   "class_or_group", "purpose", "annotation_archive_members", "image_sha256", "bytes", "random_seed")
COMPARISON_HEADER = ("dataset", "name", "status", "root", "primary_image_file_count", "all_loose_image_files",
                     "total_folder_bytes", "audited_bytes_excluding_transfer_and_macosx", "videos", "annotation_inventory",
                     "splits", "immediate_subdirectories", "file_extension_counts", "source", "paper", "license", "documentation", "compatibility")
PROPERTY_HEADER = ("dataset", "scope", "format", "width", "height", "mode", "channels", "bits_per_sample",
                   "encoding", "exif_block", "camera_make", "camera_model", "timestamp_tag_present",
                   "flir_app1", "fff_header_signature", "xmp_present", "gdal_tiff_tag_present", "observed_files")

WORKLOADS = (
    "PV panel detection", "ROI extraction", "Binary healthy/faulty classification",
    "Binary hotspot/non-hotspot classification", "Multi-class fault classification", "Hotspot localization",
    "Pixel-level thermal analysis", "Temperature-based anomaly detection", "Temporal consistency analysis",
    "Lightweight CNN training", "Cross-dataset generalization evaluation", "Raspberry Pi 4 deployment research",
)


def suitability():
    ratings = {
        0: [
            ("LOW", "Cropped panels lack full-scene panel boxes"), ("LOW", "Pre-cut ROI inputs, not ROI localization ground truth"),
            ("HIGH", "Named healthy panel and nine fault-category labels"),
            ("MEDIUM", "hot cell can be a narrow image-level target; other classes are not proven cold"),
            ("HIGH", "Ten explicit image classes with original split"), ("LOW", "No pixel or box location for the hot cell"),
            ("LOW", "Relative imagery possible, but RGB rendering and resampling limit numerical analysis"),
            ("UNKNOWN", "No validated temperature calibration or radiometry"),
            ("LOW", "Capture keys and timing clues exist; no repeated-module tracks"),
            ("HIGH", "Thousands of module crops and small inputs"),
            ("MEDIUM", "Class crosswalk and site/representation independence required"),
            ("HIGH", "Small crops for edge classification; target timing requires Pi"),
        ],
        2: [
            ("LOW", "Only module crops, no scene boxes"), ("LOW", "Input ROI exists, but no ROI extraction ground truth"),
            ("HIGH", "Explicit No-Anomaly and anomaly categories"), ("HIGH", "Two explicit hotspot classes with imbalance; define negatives carefully"),
            ("HIGH", "Twelve categorical labels"), ("LOW", "No hotspot geometry"),
            ("LOW", "24x40 grayscale intensity only"), ("UNKNOWN", "No calibration or radiometric payload confirmed"),
            ("LOW", "No verified ordered observations or grouping metadata"),
            ("HIGH", "20,000 compact labeled examples"), ("MEDIUM", "Useful crop-domain contrast after taxonomy harmonization"),
            ("HIGH", "Compact classifier inputs; evaluate preprocessing and latency on target"),
        ],
        3: [
            ("MEDIUM", "Full aerial scenes; add panel boxes"), ("MEDIUM", "Scene panels and acquisition groups; add reference ROIs"),
            ("LOW", "No locally recoverable per-image fault labels"), ("LOW", "No hotspot-specific ground truth"),
            ("LOW", "Related paper classes do not provide labels for the local files"), ("LOW", "Requires new hotspot geometry"),
            ("MEDIUM", "FLIR payload signatures in exploratory scenes; verify extraction and physics"),
            ("UNKNOWN", "Calibration and weather alignment not validated"), ("HIGH", "Seven dated groups and ordered filenames; repeat panel identity still needed"),
            ("MEDIUM", "Scenes useful after task-specific labels are added"), ("MEDIUM", "Distinct capture dates/sites are useful if provenance and independence are established"),
            ("MEDIUM", "Scene-level stress samples; add ground truth for accuracy measurement"),
        ],
        4: [
            ("LOW", "Module-scale experimental views, no panel boxes"), ("LOW", "Paired crops but no ROI ground truth"),
            ("LOW", "Electrical metrics and capture conditions do not define health class"), ("LOW", "No hotspot labels"),
            ("LOW", "Condition folders are not fault classes"), ("LOW", "No hotspot geometry"),
            ("MEDIUM", "FLIR payload signatures in sampled IR; EL is a distinct modality"),
            ("UNKNOWN", "No validated temperature conversion pipeline"),
            ("LOW", "Condition pairs share module IDs; no time series established"),
            ("LOW", "Only 11 module IDs and no task labels"), ("LOW", "Small paired collection; IR and EL cannot be pooled as independent domain tests"),
            ("LOW", "Exploratory bench inputs; no independent performance protocol"),
        ],
        5: [
            ("HIGH", "Scene-level panel polygons and matching YOLO panel boxes"), ("HIGH", "Panel corners allow panel ROI and rectification evaluation"),
            ("MEDIUM", "Generic module flag exists in original JSON; definition/validation unknown"),
            ("LOW", "Generic defect flag cannot establish hotspot classes"), ("LOW", "No local fault taxonomy"),
            ("LOW", "Panel coordinates are not hotspot coordinates"), ("MEDIUM", "FLIR signatures seen in inspected imagery; extraction needs validation"),
            ("UNKNOWN", "No verified calibrated conversion"), ("MEDIUM", "Numbered aerial frames/timestamp names provide clues; no panel track IDs"),
            ("MEDIUM", "Useful for lightweight panel detector, not supervised hotspot classifier without labeling"),
            ("MEDIUM", "Separate subsets can test shift after provenance and overlap checks"),
            ("HIGH", "Relevant full-scene input and panel targets; re-evaluate with independent groups"),
        ],
        6: [
            ("HIGH", "PV polygons in eligible training files can supply derived bounding boxes"), ("HIGH", "Panel polygon vertices are direct ROI targets"),
            ("LOW", "PV class has no health label"), ("LOW", "No hotspot class in schema"), ("LOW", "One PV detection class only"),
            ("LOW", "No hotspot-specific geometry"), ("LOW", "Stretched display JPEGs and intensity augmentations"),
            ("UNKNOWN", "No calibrated radiometry in extracted exports"),
            ("LOW", "Timestamp-like source keys, no verified panel tracks or contiguous acquisition series"),
            ("MEDIUM", "Useful for lightweight panel models; count independent sources rather than derivatives"),
            ("MEDIUM", "Potential scene-domain contrast after grouping both export versions by source"),
            ("MEDIUM", "Useful additional benchmark for panel detection with transformation control"),
        ],
    }
    for number in range(7):
        pairs = ratings.get(number, [("NOT APPLICABLE", "Dataset 1 not available")] * len(WORKLOADS))
        for index, (name, (rating, evidence)) in enumerate(zip(WORKLOADS, pairs)):
            yield number, chr(65 + index), name, rating, evidence


def generate_reports(compare, distribution, props, quality, manifest, pvf):
    def count_by(number, label, representation, split):
        return sum(count for owner, side, variant, name, count, _, _ in distribution
                   if (owner, side, variant, name) == (number, split, representation, label))

    def sample_prop(number):
        rows = [row for row in props if row[0] == number]
        dims = sorted({(row[3], row[4]) for row in rows})
        formats = ", ".join(sorted({f"{row[2]}/{row[5]}/{row[7]} bits" for row in rows}))
        models = ", ".join(sorted({row[11].replace("|", "/") for row in rows if row[11] != UNKNOWN})) or UNKNOWN
        return (
            f"{sum(row[-1] for row in rows)} permitted files; {len(dims)} distinct width × height pairs; "
            f"width {min(width for width, height in dims)}–{max(width for width, height in dims)}, height "
            f"{min(height for width, height in dims)}–{max(height for width, height in dims)}; {formats}. "
            f"Camera models reported by EXIF: {models}; JPEG EXIF blocks {sum(row[-1] for row in rows if row[9])}; "
            f"date/time tags {sum(row[-1] for row in rows if row[12])}; FLIR APP1 signatures "
            f"{sum(row[-1] for row in rows if row[13])}; FFF headers {sum(row[-1] for row in rows if row[14])}."
        )

    temporal = {
        0: "DJI-style timestamp and crop indices identify candidate capture groups. Plant IDs, module revisit identity and time series ground truth are UNKNOWN. No videos found.",
        2: "Numeric file IDs do not establish time order; no group/timestamp mapping or videos found.",
        3: "Seven date directories, scene positions, DJI counters and weather tables. The archive includes a six-frame filename-consecutive exploratory sequence, without inferred fixed cadence. No videos found.",
        4: "Module-linked pairs under two IR conditions and one EL view; no time series or videos found.",
        5: "Sequential dataset_1 indices and timestamp-like dataset_2 names. TASK-001B indicates proximity leakage risk; repeated panels are not verified. Project-level AI MP4s are outside these datasets.",
        6: "Source keys repeat because of export variants. Some keys appear timestamp-like; session structure and usable panel tracks are UNKNOWN. No videos found.",
    }
    radiometry = {
        0: "Original TIFFs are distributed RGB encodings with eight bits per sample; RGB storage does not prove a visible-light camera or pseudo-color. GDAL tags and rendered IR are not evidence of Kelvin/Celsius calibration.",
        2: "Exploratory crops decode as single-channel display JPEGs; no radiometric or temperature calibration source confirmed.",
        3: "FLIR container signatures indicate embedded camera metadata/payload candidates. Raw sensor extraction, emissivity and Celsius calibration are UNKNOWN.",
        4: "FLIR signatures occur in IR JPEGs; EL files are a separate modality. Raw sensor extraction and calibration are UNKNOWN.",
        5: "Selected eligible frames contain camera metadata and FLIR signatures. Relationship to valid per-pixel temperature and calibration is UNKNOWN.",
        6: "Exported JPEGs are resized and potentially augmented. Original sensor data and calibrated temperatures are UNKNOWN.",
    }
    details = ["# TASK-004 Dataset Audit", "",
               "Local source audit. All formal validation/test image bytes and labels were excluded from content checks. "
               "Counts for held-out data use filenames, class directories or export inventories only. "
               "For unsplit collections, pixel/header checks used only the documented exploratory IDs. "
               "No training, source changes, uploads or new dataset splits.", "",
               "Counts use files or label records as explicitly identified, not assumed physical modules. "
               "UNKNOWN means no sufficient evidence was available.",
               ""]
    for row in compare:
        number, title, status, location, count, all_images, folder_bytes, audited_bytes, videos, labels, splits, dirs, ext, source, paper, license_text, docs, compatibility = row
        details.extend([f"## Dataset {number} — {title}", ""])
        if number == 1:
            details.extend(["NOT AVAILABLE. No sample archive was created.", ""])
            continue
        details.extend([
            f"- Source tree: `{location}`; subdirectories: {dirs}.",
            f"- Folder size: {folder_bytes:,} bytes including local archives; {audited_bytes:,} bytes after excluding transfer parts and Mac metadata tree.",
            f"- Primary image count: {count:,}; all loose image files: {all_images:,}; video files: {videos}; files by extension: {ext}.",
            f"- Source: {source} Associated paper: {paper} License: {license_text}.",
            f"- Local documentation: {docs}.",
            f"- Splits: {splits}",
            f"- Annotations: {labels}. {' '.join(ANNOTATION[number])}",
            f"- Permitted image property distribution: {sample_prop(number)} See IMAGE_PROPERTIES.csv for exact counts.",
            f"- Acquisition: {temporal[number]}",
            f"- Thermal measurement status: {radiometry[number]}",
            f"- Compatibility: {compatibility}", "",
        ])
    details.extend(["## Evidence boundaries", "", "The two bundled papers are related research, not label manifests. "
                    "No known source-ID-to-plant map or common fault taxonomy was verified. For redistribution, check upstream terms for datasets whose local license is UNKNOWN. "
                    "The sample archive copies original bytes; attached subset manifests enumerate derivative metadata tables.", "",
                    "See CLASS_DISTRIBUTION.csv, DATA_QUALITY_REPORT.md and RESEARCH_SUITABILITY.csv for full evidence."])
    write_text("DATASET_AUDIT_REPORT.md", "\n".join(details))

    raw_counts = defaultdict(dict)
    for number, split, variant, name, count, unit, note in distribution:
        if number == 0 and variant == "PVF_10_Ori":
            raw_counts[split][name] = count
    pvf_report = [
        "# PVF-10 detailed report", "",
        "The canonical local inventory is PVF_10_Ori: 5,025 train TIFFs and 554 held-out test TIFFs. "
        "The two resized views and project helper folders are not independent datasets.", "",
        "## Exact original folder classes", "",
        "| Train class | Train count | Test class | Test count |", "|---|---:|---|---:|",
    ]
    for train_class, number_train in sorted(raw_counts["train"].items()):
        test_class = next(label for label in raw_counts["test"]
                          if re.sub(r"^\d+", "", label).casefold() == re.sub(r"^\d+", "", train_class).casefold())
        pvf_report.append(f"| {train_class} | {number_train} | {test_class} | {raw_counts['test'][test_class]} |")
    pvf_report += [
        "", "## Interpretation", "",
        "- The category explicitly naming cell heating is `hot cell`. The `junction box heat` class names heating at a different component; do not merge it into a hotspot-positive class without an explicit target definition. "
        "Other named fault classes are not verified thermal negatives. No box, mask, defect severity or validated temperature threshold is bundled.",
        "- Healthy class: `10healthy panel`. No source definition for repairable/irreparable hierarchy was verified; status UNKNOWN.",
        "- Cropped panels: the dataset title identifies thermal PV fault classification; file sizes, per-capture crop indices and folder structure support individual panel crops rather than complete aerial scenes.",
        "- Pixel data: original training TIFFs store RGB samples; GDAL metadata observed in training files is not thermometric calibration. PNG derivatives contain resized imagery. Absolute temperature, raw calibrated measurements and original camera model are UNKNOWN.",
        "- Color bars and overlays: see the permitted training visual spot-check below; held-out and whole-dataset prevalence UNKNOWN.",
        "- Plant IDs, coordinates-to-plant mapping and verified plant-level grouping: UNKNOWN. Grouping by filename's source-frame key is possible and does not substitute for plant-level isolation.",
        "- The original ZIP contains the main train/test representations. `PVF_10_112x112/g_test` and auxiliary folders are excluded from sampling. Training/test class prefixes differ, so use the full class strings and an explicit crosswalk.",
        "", "## Split and image checks", "",
        *["- " + item for item in quality[0]], "", sample_prop(0),
        "", "## Permitted visual spot-check", "",
        "Ten permitted training views were manually checked: original TIFFs and corresponding 112×112 PNGs for bottom dirt, junction box heat, hot cell, shadow and healthy panel. "
        "They show pseudocolor renderings, black crop/padding areas and no visible temperature scale, legend or text overlay. "
        "This is a spot-check, not a whole-dataset claim. Source stems: `DJI_20230222130057_0210_T_000003`, "
        "`DJI_20230223113816_0762_T_000005`, `DJI_20230222130057_0210_T_000005`, "
        "`DJI_20230222132420_0852_T_000007`, `DJI_20230222130057_0210_T_000011`.",
    ]
    write_text("PVF10_DETAILED_REPORT.md", "\n".join(pvf_report))

    report = [
        "# Data quality and isolation", "",
        "No validation/test images or annotation contents were opened. Holdout duplicate or corruption rates are UNKNOWN; only inventory, names and group keys were used for held-out data. "
        "The SHA-256 scan used eligible training data or documented exploratory samples. A byte-identical file check does not measure scene overlap, resampled duplicates or capture proximity.",
        "",
    ]
    for number in range(7):
        report.extend([f"## Dataset {number}", "", *["- " + item for item in quality.get(number, ["NOT AVAILABLE"])], ""])
    report += [
        "## Follow-up evidence needed", "",
        "- PVF-10: verify upstream license and dataset paper; confirm plant IDs, repairability, hotspot definition and calibration before asserting any of them.",
        "- InfraredSolarModules: harmonize classes and define a group-aware held-out protocol; metadata has no box/mask geometry.",
        "- Photovoltaic System Thermal Images: identify labeled fault instances if available and validate ordered series by date and source position.",
        "- Paired IR/EL: verify acquisition source, grouping, and label semantics; separate modality and measurement condition.",
        "- New Folder 5 and TRSAI: annotate hotspot geometry if needed; panel geometry is already available. Resolve temporal/source grouping independently of image-level splits.",
        "- Treat all exploratory manifest IDs as exposed. Keep other crops or frames of the same source group out of untouched evaluation until identity has been checked.",
    ]
    write_text("DATA_QUALITY_REPORT.md", "\n".join(report))
    sample_counts = Counter(row[0] for row in manifest)
    write_text("EXECUTIVE_SUMMARY.md", "\n".join([
        "# TASK-004 Executive Summary", "",
        "Six available datasets audited; Dataset 1 NOT AVAILABLE. No archive for 1 or 5.", "",
        *[f"- {row[0]}: {row[1]} — {row[4]:,} primary image files; {sample_counts[row[0]]} packaged image samples."
          for row in compare if row[0] != 1],
        "", "Explicit hotspot evidence: PVF-10 `hot cell` is the named heated-cell category; the distinct `junction box heat` class requires a separate target decision. "
        "InfraredSolarModules provides `Hot-Spot` and `Hot-Spot-Multi`. Confirmed healthy categories are PVF-10 `10healthy panel` and InfraredSolarModules `No-Anomaly`. "
        "TRSAI supplies PV polygons. New Folder 5 supplies panel geometry and a generic defect flag. "
        "No dataset yielded independently validated temperature calibration in this audit.",
        "", "PVF-10 and InfraredSolarModules are useful for crop classification. New Folder 5 and TRSAI are useful for panel detection/ROI. "
        "The dated scenes of Dataset 3 can support a temporal pilot after repeat identity and annotations are verified; Dataset 4 is useful for limited paired-modality inspection.",
        "", "Major limits: no confirmed hotspot geometry in local annotations, non-independent capture/export variants, domain and label shift, and incomplete provenance/calibration. "
        "See RESEARCH_SUITABILITY.csv for evidence by task.",
        "", "Sampling seed 42; sorted candidate sets; original image byte hashes verified inside archives. "
        "Published splits were respected; exploratory IDs for unsplit sets are in SAMPLE_MANIFEST.csv and must be excluded from untouched final evaluation.",
    ]))


if __name__ == "__main__":
    run()

