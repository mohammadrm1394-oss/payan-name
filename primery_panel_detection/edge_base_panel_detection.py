import cv2
from pathlib import Path
import numpy as np


def cluster_lines(coords, gap=20):
    """
    خوشه‌بندی مختصات نزدیک به هم برای حذف خطوط تکراری ناشی از ضخامت لبه‌ها
    """
    if not coords:
        return []

    coords = sorted(coords)
    clusters = [[coords[0]]]

    for c in coords[1:]:
        if abs(c - np.mean(clusters[-1])) <= gap:
            clusters[-1].append(c)
        else:
            clusters.append([c])

    return [int(np.mean(cluster)) for cluster in clusters]


def filter_lines_by_spacing(lines, tolerance_ratio=0.35, max_iterations=10):
    """
    خطوطی را که فاصله نامتعارف نسبت به الگوی غالب دارند حذف می‌کند.
    مرجع فاصله با median spacing محاسبه می‌شود.
    """
    if len(lines) < 3:
        return lines, None

    filtered = sorted(lines)

    for _ in range(max_iterations):
        if len(filtered) < 3:
            break

        spacings = np.diff(filtered)
        if len(spacings) == 0:
            break

        ref_spacing = float(np.median(spacings))
        lower = ref_spacing * (1.0 - tolerance_ratio)
        upper = ref_spacing * (1.0 + tolerance_ratio)

        outlier_idx = []
        for i, s in enumerate(spacings):
            if s < lower or s > upper:
                outlier_idx.append(i)

        if not outlier_idx:
            return filtered, ref_spacing

        remove_candidates = []

        for i in outlier_idx:
            if i == 0:
                remove_candidates.append(0)
            elif i == len(filtered) - 2:
                remove_candidates.append(len(filtered) - 1)
            else:
                prev_spacing = filtered[i] - filtered[i - 1]
                next_spacing = filtered[i + 2] - filtered[i + 1]

                prev_error = abs(prev_spacing - ref_spacing)
                next_error = abs(next_spacing - ref_spacing)

                if prev_error > next_error:
                    remove_candidates.append(i)
                else:
                    remove_candidates.append(i + 1)

        remove_idx = max(set(remove_candidates), key=remove_candidates.count)
        filtered.pop(remove_idx)

    if len(filtered) >= 2:
        spacings = np.diff(filtered)
        ref_spacing = float(np.median(spacings)) if len(spacings) else None
    else:
        ref_spacing = None

    return filtered, ref_spacing


def run_grid_line_detector(
    image_path,
    output_path="grid_test_result.png",
    canny_low=50,
    canny_high=100,
    hough_threshold=180,
    min_line_length=80,
    max_line_gap=15,
    cluster_gap=20,
    spacing_tolerance=0.35,
):
    # خواندن تصویر ورودی
    img = cv2.imread(image_path)
    if img is None:
        print(f"خطا: تصویر در مسیر مشخص شده یافت نشد: {image_path}")
        return

    h, w = img.shape[:2]
    print(f"ابعاد تصویر ورودی: {w}x{h}")

    # ۱. پیش‌پردازش تصویر
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # ۲. لبه‌یابی با Canny
    edges = cv2.Canny(enhanced, canny_low, canny_high)
 
    # ۳. اعمال تبدیل هاف احتمالی
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    vertical_raw = []
    horizontal_raw = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)

            # جداسازی خطوط عمودی
            if dx <= 10 and dy >= 20:
                vertical_raw.append(int((x1 + x2) / 2))
            # جداسازی خطوط افقی
            elif dy <= 10 and dx >= 20:
                horizontal_raw.append(int((y1 + y2) / 2))

    # ۴. خوشه‌بندی اولیه
    vertical_grid = cluster_lines(vertical_raw, gap=cluster_gap)
    horizontal_grid = cluster_lines(horizontal_raw, gap=cluster_gap)

    # ۵. فیلتر کردن خطوط با فاصله نامتعارف
    vertical_filtered, vertical_spacing = filter_lines_by_spacing(
        vertical_grid, tolerance_ratio=spacing_tolerance
    )
    horizontal_filtered, horizontal_spacing = filter_lines_by_spacing(
        horizontal_grid, tolerance_ratio=spacing_tolerance
    )

    # ۶. محاسبه min / max
    min_x = min(vertical_filtered) if vertical_filtered else None
    max_x = max(vertical_filtered) if vertical_filtered else None
    min_y = min(horizontal_filtered) if horizontal_filtered else None
    max_y = max(horizontal_filtered) if horizontal_filtered else None

    # ۷. شناسایی مستطیل‌های تشکیل شده (سلول‌ها)
    rectangles = []
    if len(vertical_filtered) >= 2 and len(horizontal_filtered) >= 2:
        for i in range(len(vertical_filtered) - 1):
            for j in range(len(horizontal_filtered) - 1):
                # مختصات هر مستطیل: [x1, y1, x2, y2]
                rect = [
                    vertical_filtered[i], 
                    horizontal_filtered[j], 
                    vertical_filtered[i+1], 
                    horizontal_filtered[j+1]
                ]
                rectangles.append(rect)

    # ۸. نمایش مختصات در کنسول
    print("\n" + "=" * 45)
    print(f"نتایج استخراج خطوط برای فایل: {image_path}")
    print("=" * 45)
    print(f"تعداد مستطیل‌های (Cells) شناسایی شده: {len(rectangles)}")
    print("-" * 45)
    
    if vertical_spacing is not None:
        print(f"فاصله مرجع عمودی: {vertical_spacing:.2f}")
    if horizontal_spacing is not None:
        print(f"فاصله مرجع افقی: {horizontal_spacing:.2f}")

    print("-" * 45)
    print(f"min_x = {min_x}, max_x = {max_x}")
    print(f"min_y = {min_y}, max_y = {max_y}")
    print("=" * 45 + "\n")

    # ۹. رسم نتایج
    annotated_img = img.copy()

    # رسم مستطیل‌های کوچک (سلول‌ها) با رنگ آبی
    for rect in rectangles:
        cv2.rectangle(annotated_img, (rect[0], rect[1]), (rect[2], rect[3]), (255, 255, 255), 2)

    # رسم خطوط شبکه سراسری با رنگ سبز
    # for x in vertical_filtered:
    #     cv2.line(annotated_img, (x, 0), (x, h - 1), (0, 255, 0), 2)

    # for y in horizontal_filtered:
    #     cv2.line(annotated_img, (0, y), (w - 1, y), (0, 255, 0), 2)

    # رسم کادر دور کل محدوده پیدا شده با رنگ قرمز (اگر موجود باشد)
    if min_x is not None and max_x is not None and min_y is not None and max_y is not None:
        cv2.rectangle(annotated_img, (min_x, min_y), (max_x, max_y), (0, 255, 255), 2)

    # ۱۰. نمایش و ذخیره
    cv2.imwrite(output_path, annotated_img)
    cv2.imshow("grid_result", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(f"تصویر خروجی با موفقیت در مسیر زیر ذخیره شد:\n --> {output_path}")
    return rectangles


if __name__ == "__main__":
    test_image = str(Path(__file__).resolve().parents[0] / "dataset/New folder (5)/dataset_1/images/084R.jpg")
    detected_cells = run_grid_line_detector(
        test_image,
        output_path="test_detected_grid.png",
        canny_low=50,
        canny_high=150,
        hough_threshold=180,
        min_line_length=80,
        max_line_gap=15,
        cluster_gap=20,
        spacing_tolerance=0.35,
    )
