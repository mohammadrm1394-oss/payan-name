# -*- coding: utf-8 -*-
"""
Created on Sat Jul  4 11:16:36 2026

@author: Mohammad
"""

import cv2
from pathlib import Path
import numpy as np
import os
from glob import glob
from tqdm import tqdm


# ---------------------------
#  Utility: compute Masked CDF
# ---------------------------
def compute_masked_cdf(gray, threshold=15):
    """
    محاسبه CDF فقط برای پیکسل‌های بدنه پنل (پیکسل‌های روشن‌تر از آستانه مشخص‌شده)
    """
    # ساخت ماسک: پیکسل‌هایی که از آستانه بزرگتر هستند (بدنه پنل)
    mask = (gray > threshold).astype(np.uint8) * 255
    
    # اگر کل تصویر تیره بود (حالت استثنا)، هیستوگرام ساده می‌گیریم
    if np.sum(mask) == 0:
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    else:
        # محاسبه هیستوگرام فقط در ناحیه ماسک
        hist = cv2.calcHist([gray], [0], mask, [256], [0, 256]).ravel()
        
    cdf = hist.cumsum()
    cdf = cdf / cdf[-1]  # نرمال‌سازی به بازه [0, 1]
    return cdf


# ---------------------------
#  Step 1: Build Reference CDF (Masked)
# ---------------------------
def build_reference_cdf(ref_folder, threshold=15):
    ref_paths = glob(os.path.join(ref_folder, "*"))
    cdfs = []
    for p in tqdm(ref_paths, desc="Building reference CDF (Masked)"):
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # تغییر اندازه برای یکپارچگی
        img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)

        # محاسبه CDF ماسک‌شده
        cdfs.append(compute_masked_cdf(img, threshold))

    if len(cdfs) == 0:
        raise ValueError("No reference images found!")

    # میانگین‌گیری از تمام CDFها برای ساخت توزیع مرجع پایدار
    ref_cdf = np.mean(cdfs, axis=0)
    return ref_cdf


# ---------------------------
#  Step 2: Apply Masked Histogram Matching
# ---------------------------
def masked_histogram_match(src_gray, ref_cdf, threshold=15):
    # تفکیک پیکسل‌های واقعی پنل از پس‌زمینه
    mask = src_gray > threshold
    
    # محاسبه CDF فقط برای بخش‌های غیر مشکی تصویر ورودی
    src_cdf = compute_masked_cdf(src_gray, threshold)

    # جدول نگاشت (Look-Up Table)
    mapping = np.zeros(256, dtype=np.uint8)

    for i in range(256):
        diff = np.abs(ref_cdf - src_cdf[i])
        mapping[i] = np.argmin(diff)

    # اعمال نگاشت روی کل تصویر
    matched = mapping[src_gray]
    
    # بازگرداندن پس‌زمینه به مشکی مطلق (تا پد اطراف پنل خراب نشود)
    matched[~mask] = 0
    
    return matched


# ---------------------------
#  Step 3: Full pipeline for a folder
# ---------------------------
def process_folder(input_folder, output_folder, ref_cdf, threshold=15):
    os.makedirs(output_folder, exist_ok=True)
    img_paths = glob(os.path.join(input_folder, "*"))

    for p in tqdm(img_paths, desc="Processing detected panels"):
        filename = os.path.basename(p)

        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # تغییر سایز استاندارد به 112x112
        img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)

        # اعمال تطبیق هیستوگرام با در نظر گرفتن ماسک
        matched = masked_histogram_match(img, ref_cdf, threshold)

        # ذخیره خروجی خاکستری
        gray_out = os.path.join(output_folder, filename.replace(".png", "_gray_matched.png"))
        cv2.imwrite(gray_out, matched)

        # اعمال و ذخیره کولرمپ حرارتی (COLORMAP_HOT)
        hot = cv2.applyColorMap(matched, cv2.COLORMAP_HOT)
        color_out = os.path.join(output_folder, filename.replace(".png", "_hot_matched.png"))
        cv2.imwrite(color_out, hot)


# ---------------------------
#  Main
# ---------------------------
if __name__ == "__main__":
    # آستانه شدت پیکسل برای تشخیص پس‌زمینه سیاه (پیکسل‌های زیر این مقدار پس‌زمینه محسوب می‌شوند)
    BACKGROUND_THRESHOLD = 15  
    
    REF_FOLDER = str(Path(__file__).resolve().parents[1] / "dataset/New folder/PVF-10/PVF_10_112x112/train/ref_images")          # پوشه تصاویر FPV مرجع
    INPUT_FOLDER = str(Path(__file__).resolve().parents[1] / "dataset/New folder (5)/dataset_1/images/panel")   # پوشه پنل‌های دیتکت‌شده
    OUTPUT_FOLDER = str(Path(__file__).resolve().parents[1] / "dataset/New folder (5)/dataset_1/images/match")   # خروجی

    print("Building reference distribution (ignoring black padding)...")
    ref_cdf = build_reference_cdf(REF_FOLDER, threshold=BACKGROUND_THRESHOLD)

    print("Processing detected panels with Masked Histogram Matching...")
    process_folder(INPUT_FOLDER, OUTPUT_FOLDER, ref_cdf, threshold=BACKGROUND_THRESHOLD)

    print("Done. Outputs successfully saved to:", OUTPUT_FOLDER)
