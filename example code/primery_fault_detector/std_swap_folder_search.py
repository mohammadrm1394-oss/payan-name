# -*- coding: utf-8 -*-
"""
Created on Sat Jul 11 13:33:22 2026

@author: Mohammad
"""

# -*- coding: utf-8 -*-

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path




def analyze_panel_hot_tail(
    image_path,
    mask_threshold=10,

    # branch 1: local hotspot detection
    alpha_iqr=1.5,
    hot_ratio_min=0.003,
    largest_area_min=15,
    tail_diff_min=15,

    # branch 2: global / large-region abnormal heating
    std_threshold=18.0,
    width_90_min=30.0,
    side_diff_min=20.0,

    show=False
):
    """
    suspicious = local_hotspot_fault OR global_imbalance_fault
    """

    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
    else:
        gray = img.copy()
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = gray.astype(np.uint8)

    panel_mask = (gray > mask_threshold).astype(np.uint8)
    valid_pixels = gray[panel_mask > 0]

    if valid_pixels.size == 0:
        raise ValueError("No valid panel pixels found. Try lowering mask_threshold.")

    valid_pixels_count = valid_pixels.size

    p5, p10, p25, p50, p75, p90, p95, p98, p99 = np.percentile(
        valid_pixels,
        [5, 10, 25, 50, 75, 90, 95, 98, 99]
    )

    iqr = p75 - p25
    width_80 = p90 - p10
    width_90 = p95 - p10
    tail_diff_98 = p98 - p50
    tail_diff_99 = p99 - p50
    std_dev = np.std(valid_pixels)

    if iqr < 14 :
        t_hot = p75 + alpha_iqr * iqr
    else :
        t_hot = p50 + (width_90/width_80)*iqr
    t_hot = min(t_hot, 255)

    hot_mask = np.zeros_like(gray, dtype=np.uint8)
    hot_mask[(gray > t_hot) & (panel_mask > 0)] = 255

    hot_pixels_count = np.count_nonzero(hot_mask)
    hot_ratio = hot_pixels_count / valid_pixels_count

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        hot_mask,
        connectivity=8
    )

    largest_area = 0
    largest_label = -1

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area > largest_area:
            largest_area = area
            largest_label = label

    largest_component_mask = np.zeros_like(gray, dtype=np.uint8)
    if largest_label != -1:
        largest_component_mask[labels == largest_label] = 255

    h, w = gray.shape

    left_half = gray[:, :w // 2]
    right_half = gray[:, w // 2:]
    left_mask = panel_mask[:, :w // 2]
    right_mask = panel_mask[:, w // 2:]

    top_half = gray[:h // 2, :]
    bottom_half = gray[h // 2:, :]
    top_mask = panel_mask[:h // 2, :]
    bottom_mask = panel_mask[h // 2:, :]

    left_valid = left_half[left_mask > 0]
    right_valid = right_half[right_mask > 0]
    top_valid = top_half[top_mask > 0]
    bottom_valid = bottom_half[bottom_mask > 0]

    left_mean = float(np.mean(left_valid)) if left_valid.size > 0 else 0.0
    right_mean = float(np.mean(right_valid)) if right_valid.size > 0 else 0.0
    top_mean = float(np.mean(top_valid)) if top_valid.size > 0 else 0.0
    bottom_mean = float(np.mean(bottom_valid)) if bottom_valid.size > 0 else 0.0

    side_diff_lr = abs(left_mean - right_mean)
    side_diff_tb = abs(top_mean - bottom_mean)
    max_side_diff = max(side_diff_lr, side_diff_tb)

    cond_hot_ratio = hot_ratio > hot_ratio_min
    cond_largest_area = largest_area > largest_area_min
    cond_tail_diff = tail_diff_99 > tail_diff_min

    local_fault = cond_hot_ratio and cond_largest_area and cond_tail_diff

    cond_std = std_dev > std_threshold
    cond_width = width_90 > width_90_min
    cond_side_diff = max_side_diff > side_diff_min

    global_fault = cond_std and (cond_width or cond_side_diff)

    suspicious = local_fault or global_fault

    result = {
        "image_path": image_path,
        "valid_pixels_count": int(valid_pixels_count),

        "p5": float(p5),
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "p95": float(p95),
        "p98": float(p98),
        "p99": float(p99),

        "iqr": float(iqr),
        "std_dev": float(std_dev),
        "width_80": float(width_80),
        "width_90": float(width_90),
        "tail_diff_98": float(tail_diff_98),
        "tail_diff_99": float(tail_diff_99),

        "t_hot": float(t_hot),
        "hot_pixels_count": int(hot_pixels_count),
        "hot_ratio": float(hot_ratio),
        "hot_ratio_percent": float(hot_ratio * 100.0),
        "largest_hot_area": int(largest_area),

        "left_mean": float(left_mean),
        "right_mean": float(right_mean),
        "top_mean": float(top_mean),
        "bottom_mean": float(bottom_mean),
        "side_diff_lr": float(side_diff_lr),
        "side_diff_tb": float(side_diff_tb),
        "max_side_diff": float(max_side_diff),

        "cond_hot_ratio": bool(cond_hot_ratio),
        "cond_largest_area": bool(cond_largest_area),
        "cond_tail_diff": bool(cond_tail_diff),

        "cond_std": bool(cond_std),
        "cond_width": bool(cond_width),
        "cond_side_diff": bool(cond_side_diff),

        "local_fault": bool(local_fault),
        "global_fault": bool(global_fault),
        "suspicious": bool(suspicious)
    }

    if show:
        visualize_result(
            gray=gray,
            panel_mask=panel_mask,
            hot_mask=hot_mask,
            largest_component_mask=largest_component_mask,
            valid_pixels=valid_pixels,
            result=result
        )

    return result


def visualize_result(
    gray,
    panel_mask,
    hot_mask,
    largest_component_mask,
    valid_pixels,
    result
):
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    overlay = gray_bgr.copy()
    overlay[hot_mask > 0] = [0, 0, 255]

    largest_overlay = gray_bgr.copy()
    largest_overlay[largest_component_mask > 0] = [0, 255, 255]

    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    largest_overlay_rgb = cv2.cvtColor(largest_overlay, cv2.COLOR_BGR2RGB)

    fig, axs = plt.subplots(2, 3, figsize=(16, 8))

    axs[0, 0].imshow(gray, cmap="gray")
    axs[0, 0].set_title("Input Panel Gray")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(panel_mask, cmap="gray")
    axs[0, 1].set_title("Valid Panel Mask")
    axs[0, 1].axis("off")

    axs[0, 2].imshow(hot_mask, cmap="hot")
    axs[0, 2].set_title("Hot Mask")
    axs[0, 2].axis("off")

    axs[1, 0].imshow(overlay_rgb)
    axs[1, 0].set_title("Hot Pixels Overlay")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(largest_overlay_rgb)
    axs[1, 1].set_title("Largest Hot Component")
    axs[1, 1].axis("off")

    axs[1, 2].hist(valid_pixels.ravel(), bins=64, color="gray", edgecolor="black")
    axs[1, 2].axvline(result["p50"], color="blue", linestyle="--", label=f"P50={result['p50']:.1f}")
    axs[1, 2].axvline(result["p75"], color="green", linestyle="--", label=f"P75={result['p75']:.1f}")
    axs[1, 2].axvline(result["p99"], color="orange", linestyle="--", label=f"P99={result['p99']:.1f}")
    axs[1, 2].axvline(result["t_hot"], color="red", linestyle="-", label=f"T_hot={result['t_hot']:.1f}")
    axs[1, 2].set_title("Valid Pixel Histogram")
    axs[1, 2].set_xlabel("Gray intensity")
    axs[1, 2].set_ylabel("Count")
    axs[1, 2].legend()

    decision_text = "SUSPICIOUS" if result["suspicious"] else "NORMAL"

    fig.suptitle(
        f"{decision_text} | "
        f"HotRatio={result['hot_ratio_percent']:.3f}% | "
        f"LargestArea={result['largest_hot_area']} px | "
        f"P99-P50={result['tail_diff_99']:.2f} | "
        f"STD={result['std_dev']:.2f} | "
        f"SideDiff={result['max_side_diff']:.2f}",
        fontsize=13
    )

    plt.tight_layout()
    plt.show()


def print_result(result):
    print("\n================ Screening Result ================")
    print(f"Image: {result['image_path']}")
    print("--------------------------------------------------")
    print(f"Valid pixels:           {result['valid_pixels_count']}")
    print(f"P25:                    {result['p25']:.2f}")
    print(f"P50 / Median:           {result['p50']:.2f}")
    print(f"P75:                    {result['p75']:.2f}")
    print(f"P95:                    {result['p95']:.2f}")
    print(f"P98:                    {result['p98']:.2f}")
    print(f"P99:                    {result['p99']:.2f}")
    print("--------------------------------------------------")
    print(f"IQR:                    {result['iqr']:.2f}")
    print(f"STD:                    {result['std_dev']:.2f}")
    print(f"Width 80% P90-P10:      {result['width_80']:.2f}")
    print(f"Width 90% P95-P5:       {result['width_90']:.2f}")
    print(f"Tail diff P98-P50:      {result['tail_diff_98']:.2f}")
    print(f"Tail diff P99-P50:      {result['tail_diff_99']:.2f}")
    print("--------------------------------------------------")
    print(f"Adaptive T_hot:         {result['t_hot']:.2f}")
    print(f"Hot pixels:             {result['hot_pixels_count']}")
    print(f"Hot ratio:              {result['hot_ratio_percent']:.4f}%")
    print(f"Largest hot component:  {result['largest_hot_area']} px")
    print("--------------------------------------------------")
    print(f"Left mean:              {result['left_mean']:.2f}")
    print(f"Right mean:             {result['right_mean']:.2f}")
    print(f"Top mean:               {result['top_mean']:.2f}")
    print(f"Bottom mean:            {result['bottom_mean']:.2f}")
    print(f"Left-Right diff:        {result['side_diff_lr']:.2f}")
    print(f"Top-Bottom diff:        {result['side_diff_tb']:.2f}")
    print(f"Max side diff:          {result['max_side_diff']:.2f}")
    print("--------------------------------------------------")
    print(f"Condition hot ratio:    {result['cond_hot_ratio']}")
    print(f"Condition largest area: {result['cond_largest_area']}")
    print(f"Condition tail diff:    {result['cond_tail_diff']}")
    print(f"Local fault:            {result['local_fault']}")
    print("--------------------------------------------------")
    print(f"Condition std:          {result['cond_std']}")
    print(f"Condition width:        {result['cond_width']}")
    print(f"Condition side diff:    {result['cond_side_diff']}")
    print(f"Global fault:           {result['global_fault']}")
    print("--------------------------------------------------")
    print(f"Final decision:         {'SUSPICIOUS' if result['suspicious'] else 'NORMAL'}")
    print("==================================================\n")


def analyze_folder(
    folder_path,
    recursive=False,

    mask_threshold=10,

    alpha_iqr=1.5,
    hot_ratio_min=0.003,
    largest_area_min=15,
    tail_diff_min=15,

    std_threshold=18.0,
    width_90_min=30.0,
    side_diff_min=20.0
):
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist:\n{folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Path is not a folder:\n{folder}")

    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

    if recursive:
        image_files = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in valid_extensions
        )
    else:
        image_files = sorted(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in valid_extensions
        )

    total_images = len(image_files)

    if total_images == 0:
        print(f"No image files found in:\n{folder}")
        return None

    suspicious_count = 0
    normal_count = 0
    failed_count = 0

    suspicious_files = []
    normal_files = []
    failed_files = []

    print("=" * 80)
    print("BATCH ANALYSIS STARTED")
    print("=" * 80)
    print(f"Folder path: {folder}")
    print(f"Total images found: {total_images}")
    print("=" * 80)

    for idx, image_path in enumerate(image_files, start=1):
        try:
            result = analyze_panel_hot_tail(
                image_path=str(image_path),
                mask_threshold=mask_threshold,

                alpha_iqr=alpha_iqr,
                hot_ratio_min=hot_ratio_min,
                largest_area_min=largest_area_min,
                tail_diff_min=tail_diff_min,

                std_threshold=std_threshold,
                width_90_min=width_90_min,
                side_diff_min=side_diff_min,

                show=False
            )

            if result["suspicious"]:
                suspicious_count += 1
                suspicious_files.append(str(image_path))
                label = "SUSPICIOUS"
            else:
                normal_count += 1
                normal_files.append(str(image_path))
                label = "NORMAL"

            print(f"[{idx:4d}/{total_images:4d}] {label:12s} | {image_path.name}")

        except Exception as e:
            failed_count += 1
            failed_files.append((str(image_path), str(e)))
            print(f"[{idx:4d}/{total_images:4d}] ERROR        | {image_path.name} | {e}")

    processed_count = suspicious_count + normal_count

    suspicious_percent = (suspicious_count / processed_count * 100.0) if processed_count > 0 else 0.0
    normal_percent = (normal_count / processed_count * 100.0) if processed_count > 0 else 0.0

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Total images:           {total_images}")
    print(f"Processed successfully: {processed_count}")
    print(f"Failed:                 {failed_count}")
    print("-" * 80)
    print(f"Suspicious:             {suspicious_count} ({suspicious_percent:.2f}%)")
    print(f"Non-suspicious:         {normal_count} ({normal_percent:.2f}%)")
    print("=" * 80)

    return {
        "folder_path": str(folder),
        "total_images": total_images,
        "processed_count": processed_count,
        "failed_count": failed_count,
        "suspicious_count": suspicious_count,
        "normal_count": normal_count,
        "suspicious_percent": suspicious_percent,
        "normal_percent": normal_percent,
        "suspicious_files": suspicious_files,
        "normal_files": normal_files,
        "failed_files": failed_files
    }


def plot_std_threshold_scan(
    folder_path,
    recursive=False,

    std_min=14,
    std_max=25,

    mask_threshold=10,

    alpha_iqr=1.5,
    hot_ratio_min=0.003,
    largest_area_min=15,
    tail_diff_min=15,

    width_90_min=30.0,
    side_diff_min=20.0
):
    """
    Scan std_threshold from std_min to std_max and plot:
    - suspicious count
    - normal count
    """

    std_values = list(range(std_min, std_max + 1))
    suspicious_counts = []
    normal_counts = []
    failed_counts = []

    print("\n" + "=" * 80)
    print("STD THRESHOLD SCAN STARTED")
    print("=" * 80)

    for std_th in std_values:
        print(f"\nRunning for std_threshold = {std_th}")

        summary = analyze_folder(
            folder_path=folder_path,
            recursive=recursive,

            mask_threshold=mask_threshold,

            alpha_iqr=alpha_iqr,
            hot_ratio_min=hot_ratio_min,
            largest_area_min=largest_area_min,
            tail_diff_min=tail_diff_min,

            std_threshold=std_th,
            width_90_min=width_90_min,
            side_diff_min=side_diff_min
        )

        if summary is None:
            suspicious_counts.append(0)
            normal_counts.append(0)
            failed_counts.append(0)
        else:
            suspicious_counts.append(summary["suspicious_count"])
            normal_counts.append(summary["normal_count"])
            failed_counts.append(summary["failed_count"])

    plt.figure(figsize=(12, 6))
    plt.plot(std_values, suspicious_counts, marker="o", linewidth=2, label="Suspicious count")
    plt.plot(std_values, normal_counts, marker="s", linewidth=2, label="Normal count")
    plt.plot(std_values, failed_counts, marker="x", linewidth=2, label="Failed count")

    plt.title("Effect of std_threshold on suspicious/normal counts")
    plt.xlabel("std_threshold")
    plt.ylabel("Number of images")
    plt.xticks(std_values)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 80)
    print("STD THRESHOLD SCAN SUMMARY")
    print("=" * 80)
    print(f"{'std_threshold':>15} | {'suspicious':>12} | {'normal':>10} | {'failed':>8}")
    print("-" * 80)

    for i in range(len(std_values)):
        print(
            f"{std_values[i]:>15} | "
            f"{suspicious_counts[i]:>12} | "
            f"{normal_counts[i]:>10} | "
            f"{failed_counts[i]:>8}"
        )

    return {
        "std_values": std_values,
        "suspicious_counts": suspicious_counts,
        "normal_counts": normal_counts,
        "failed_counts": failed_counts
    }


if __name__ == "__main__":

    #folder_path = r"D:\DARSI\payan-name\dataset\New folder\PVF-10\PVF_10_112x112\train\05hot cell"
    folder_path = str(Path(__file__).resolve().parents[1] / "dataset/New folder/PVF-10/PVF_10_112x112/train/03Debris cover")

    # اجرای عادی روی یک std_threshold مشخص
    summary = analyze_folder(
    folder_path=folder_path,
    
    # سخت‌گیرانه‌تر کردن تشخیص لکه‌های داغ کوچک
    hot_ratio_min=0.008,    # از 0.003 به 0.008 افزایش یافت
    largest_area_min=25,    # از 15 به 25 افزایش یافت
    tail_diff_min=20,       # از 15 به 20 افزایش یافت (مهم برای حذف نویز)

    # تنظیم بهینه برای تشخیص Short Circuit بدون لو رفتن پنل سالم
    std_threshold=21.0,     # بر اساس نمودارهای تو، 21 نقطه تعادل بهتری است
    width_90_min=35.0, 
    side_diff_min=25.0
    )

    # اسکن بازه std_threshold از 14 تا 25 و رسم نمودار
    scan_result = plot_std_threshold_scan(
        folder_path=folder_path,
        recursive=False,

        std_min=14,
        std_max=32,

        mask_threshold=10,

        #alpha_iqr=1,
        alpha_iqr=1.5,
        hot_ratio_min=0.001,#00.2
        largest_area_min=10,#15
        tail_diff_min=9,#10

        width_90_min=30.0,
        side_diff_min=20.0
    )
