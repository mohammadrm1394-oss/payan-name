"""Native-resolution features; authorized manifests are the only image input."""
import csv
import hashlib
import io
import math
from collections import defaultdict
from time import perf_counter_ns

import numpy as np
from PIL import Image

from prepare_subset import MANIFESTS, RESULTS, ROOT, isolated_path, read_csv, write_csv

STATS = ("mean median std min max p90 p95 p99 max_minus_median p99_minus_median iqr skewness kurtosis").split()
STRUCTURE = ("max_local3_minus_median max_local5_minus_median local_contrast entropy gradient_mean gradient_max laplacian_variance").split()
REGIONS = ("bright_ratio components largest_area_ratio mean_area compactness centroid_x centroid_y border_distance_px").split()
BRIGHT = [f"{region}_k{multiple}" for multiple in (1, 2, 3) for region in REGIONS]
FEATURES = STATS + STRUCTURE + BRIGHT
BASES = ("max_minus_median", "p99_minus_median", "max_local3_minus_median", "max_local5_minus_median", "bright_ratio_k1", "bright_ratio_k2", "bright_ratio_k3", "local_contrast")
REPRESENTATIONS = {0: ("gray_raw", "gray_minmax", "gray_robust", "rgb_r", "rgb_g", "rgb_b"), 2: ("gray_raw", "gray_minmax", "gray_robust")}


def runs(binary):
    padded = np.pad(binary.astype(np.int8), ((0, 0), (1, 1)))
    starts = np.argwhere(np.diff(padded, axis=1) == 1)
    stops = np.argwhere(np.diff(padded, axis=1) == -1)
    parent = list(range(len(starts)))
    touching = []
    previous_start = 0
    previous_end = 0
    current_start = 0
    current_row = -2

    def find(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, ((row, left), (_, right)) in enumerate(zip(starts, stops)):
        if row != current_row:
            if row == current_row + 1:
                previous_start, previous_end = current_start, index
            else:
                previous_start = previous_end = index
            current_start, current_row = index, row
        for neighbor in range(previous_start, previous_end):
            if starts[neighbor, 1] >= right:
                break
            overlap = min(right, stops[neighbor, 1]) - max(left, starts[neighbor, 1])
            if overlap > 0:
                parent[find(neighbor)] = find(index)
                touching.append((index, overlap))
    groups = defaultdict(list)
    for index, ((row, left), (_, right)) in enumerate(zip(starts.tolist(), stops.tolist())):
        groups[find(index)].append((row, left, right))
    overlaps = defaultdict(int)
    for index, amount in touching:
        overlaps[find(index)] += int(amount)
    return [(segments, overlaps[key]) for key, segments in groups.items()]


def mask_background(rgb):
    black = np.max(rgb, axis=2) == 0
    foreground = np.ones(black.shape, dtype=bool)
    height, width = black.shape
    for segments, _ in runs(black):
        if any(row in (0, height - 1) or left == 0 or right == width for row, left, right in segments):
            for row, left, right in segments:
                foreground[row, left:right] = False
    return foreground


def luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])


def normalize(array, foreground, limits):
    if not np.any(foreground):
        return np.zeros_like(array)
    low, high = np.percentile(array[foreground], limits)
    return np.clip((array - low) / (high - low), 0, 1) if high > low else np.zeros_like(array)


def distance_map(mask):
    output = np.zeros(mask.shape, dtype=np.uint16)
    layer = mask.copy()
    while np.any(layer):
        output += layer
        padded = np.pad(layer, 1)
        layer = layer & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return output


def scalar_features(values, details):
    q1, median, q3, p90, p95, p99 = np.percentile(values, (25, 50, 75, 90, 95, 99))
    mean, std = values.mean(), values.std()
    minimum, maximum = values.min(), values.max()
    centered = (values - mean) / std if std > 1e-12 else None
    numbers = (mean, median, std, minimum, maximum, p90, p95, p99, maximum - median, p99 - median,
               q3 - q1, np.mean(centered**3) if centered is not None else np.nan,
               np.mean(centered**4) - 3 if centered is not None else np.nan)
    details.update(zip(STATS, numbers))


def integral_windows(array, window):
    summed = np.pad(array, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return summed[window:, window:] + summed[:-window, :-window] - summed[:-window, window:] - summed[window:, :-window]


def all_features(array, mask, distance, scale):
    values = array[mask]
    details = dict.fromkeys(FEATURES, np.nan)
    if not values.size:
        return details
    scalar_features(values, details)
    median, std = details["median"], details["std"]
    for window in (3, 5):
        valid = integral_windows(mask.astype(np.int32), window) == window * window
        local_sum = integral_windows(array, window)[valid]
        if local_sum.size:
            local_mean = local_sum / (window * window)
            details[f"max_local{window}_minus_median"] = local_mean.max() - median
            if window == 3:
                squared = integral_windows(array**2, window)[valid] / (window * window)
                details["local_contrast"] = np.sqrt(np.maximum(0, squared - local_mean**2)).mean()
    counts = np.histogram(values, bins=64, range=(0, scale))[0]
    proportions = counts[counts > 0] / values.size
    details["entropy"] = -np.sum(proportions * np.log2(proportions))
    center = array[1:-1, 1:-1]
    stencil = mask[1:-1, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:] & mask[:-2, 1:-1] & mask[2:, 1:-1]
    if stencil.any():
        vertical = (array[2:, 1:-1] - array[:-2, 1:-1])[stencil]
        horizontal = (array[1:-1, 2:] - array[1:-1, :-2])[stencil]
        gradient = np.hypot(vertical, horizontal) / 2
        details["gradient_mean"], details["gradient_max"] = gradient.mean(), gradient.max()
        details["laplacian_variance"] = (array[1:-1, :-2] + array[1:-1, 2:] + array[:-2, 1:-1] +
                                         array[2:, 1:-1] - 4 * center)[stencil].var()
    height, width = array.shape
    for multiple in (1, 2, 3):
        bright = mask & (array > median + multiple * std)
        components = runs(bright) if bright.any() else []
        suffix = f"_k{multiple}"
        details["bright_ratio" + suffix] = bright.sum() / values.size
        details["components" + suffix] = len(components)
        if not components:
            details["largest_area_ratio" + suffix] = 0
            continue
        areas = [sum(right - left for _, left, right in segments) for segments, _ in components]
        selected = int(np.argmax(areas))
        segments, joins = components[selected]
        area = areas[selected]
        perimeter = sum(2 * (right - left + 1) for _, left, right in segments) - 2 * joins
        details["largest_area_ratio" + suffix] = area / values.size
        details["mean_area" + suffix] = np.mean(areas)
        details["compactness" + suffix] = 4 * math.pi * area / perimeter**2
        details["centroid_x" + suffix] = sum((left + right - 1) * (right - left) / 2 for _, left, right in segments) / area / max(1, width - 1)
        details["centroid_y" + suffix] = sum(row * (right - left) for row, left, right in segments) / area / max(1, height - 1)
        brightest = max(components, key=lambda component: max(array[row, left:right].max() for row, left, right in component[0]))
        details["border_distance_px" + suffix] = min(distance[row, left:right].min() for row, left, right in brightest[0]) - 1
    return details


def image_and_representations(number, content):
    with Image.open(io.BytesIO(content)) as image:
        if number == 2:
            assert image.mode == "L" and image.size == (24, 40)
        raw = np.asarray(image.convert("RGB") if number == 0 else image).copy()
    return raw


def representations(number, raw):
    gray = luma(raw) if number == 0 else raw.astype(float)
    mask = mask_background(raw) if number == 0 else np.ones(gray.shape, dtype=bool)
    versions = [("gray_raw", gray), ("gray_minmax", normalize(gray, mask, (0, 100))),
                ("gray_robust", normalize(gray, mask, (2, 98)))]
    if number == 0:
        versions.extend((f"rgb_{channel}", raw[:, :, index].astype(float)) for index, channel in enumerate("rgb"))
    return mask, versions


def main(number):
    filename = "dataset_0_training_ids.csv" if number == 0 else "dataset_2_exploratory_ids.csv"
    manifests = read_csv(MANIFESTS / filename)
    allowed = ROOT / ("dataset/New folder/PVF-10/PVF_10_Ori/train" if number == 0 else "dataset/New folder (2)/InfraredSolarModules/images")
    if number == 2:
        reserved = {row["path"] for row in read_csv(MANIFESTS / "dataset_2_reserved_ids.csv")}
        assert not reserved.intersection(row["path"] for row in manifests)
    RESULTS.mkdir(exist_ok=True)
    fields = ["image_id", "label", "representation", *FEATURES]
    time_rows, integrity = [], []
    with (RESULTS / f"dataset_{number}_features.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for index, row in enumerate(manifests):
            path = isolated_path(row["path"], allowed)
            started = perf_counter_ns()
            content = path.read_bytes()
            raw = image_and_representations(number, content)
            loaded = perf_counter_ns()
            mask, versions = representations(number, raw)
            distance = distance_map(mask)
            pending = []
            for representation, values in versions:
                if representation.startswith("rgb"):
                    details = {}
                    if mask.any():
                        scalar_features(values[mask], details)
                else:
                    details = all_features(values, mask, distance, 1 if representation != "gray_raw" else 255)
                pending.append((representation, details))
            finished = perf_counter_ns()
            for representation, details in pending:
                serialized = {key: format(float(value), ".10g") if np.isfinite(value) else "" for key, value in details.items()}
                writer.writerow(dict(image_id=row["image_id"], label=row["label"], representation=representation, **serialized))
            dark = np.max(raw, axis=2) <= 5 if number == 0 else raw <= 5
            black = np.max(raw, axis=2) == 0 if number == 0 else raw == 0
            checks = {}
            if number == 0:
                whole, masked = {}, pending[0][1]
                scalar_features(versions[0][1].ravel(), whole)
                checks = {f"masked_minus_full_{field}": (masked[field]-whole[field]) if mask.any() else ""
                          for field in ("median", "p99_minus_median", "max_minus_median")}
                checks["removed_black_pixels"] = int((black & ~mask).sum())
            integrity.append(dict(image_id=row["image_id"], label=row["label"], source_key=row.get("source_key", ""),
                                  file_sha256=hashlib.sha256(content).hexdigest(), pixel_sha256=hashlib.sha256(str(raw.shape).encode() + raw.tobytes()).hexdigest(),
                                  foreground_pixels=int(mask.sum()), total_pixels=mask.size, retained_dark_pixels=int((mask & dark).sum()),
                                  retained_black_pixels=int((mask & black).sum()), mask_status="EMPTY" if not mask.any() else ("SMALL" if mask.mean() < .1 else "OK"),
                                  **checks))
            time_rows.append(dict(dataset=number, image_id=row["image_id"], width=raw.shape[1], height=raw.shape[0],
                                  loading_ms=(loaded-started)/1e6, feature_ms=(finished-loaded)/1e6))
            if (index + 1) % 1000 == 0:
                print(f"Dataset {number}: {index + 1}/{len(manifests)}", flush=True)
    for name, rows in ((f"image_integrity_{number}.csv", integrity), (f"processing_times_{number}.csv", time_rows)):
        write_csv(RESULTS / name, rows[0].keys(), rows)
    print(f"Dataset {number}: {len(manifests)} complete", flush=True)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]))
