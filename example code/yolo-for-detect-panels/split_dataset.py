# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 11:11:36 2026

@author: Mohammad
"""

import os
from pathlib import Path
import random
import shutil

# -----------------------------
# تنظیمات
# -----------------------------
dataset_root = str(Path(__file__).resolve().parents[1] / "dataset/New folder (5)/dataset_1/output")   # پوشه اصلی دیتاست
image_exts = [".jpg", ".jpeg", ".png"]

train_ratio = 0.7
val_ratio = 0.2
test_ratio = 0.1

random_seed = 42

class_names = ["panel"]   # فعلاً فقط یک کلاس

# -----------------------------
# بررسی نسبت‌ها
# -----------------------------
total_ratio = train_ratio + val_ratio + test_ratio
if abs(total_ratio - 1.0) > 1e-6:
    raise ValueError("Sum of train/val/test ratios must be 1.0")

random.seed(random_seed)

images_dir = os.path.join(dataset_root, "images")
labels_dir = os.path.join(dataset_root, "labels")

# پوشه‌های خروجی
split_image_dirs = {
    "train": os.path.join(images_dir, "train"),
    "val": os.path.join(images_dir, "val"),
    "test": os.path.join(images_dir, "test"),
}
split_label_dirs = {
    "train": os.path.join(labels_dir, "train"),
    "val": os.path.join(labels_dir, "val"),
    "test": os.path.join(labels_dir, "test"),
}

# ساخت پوشه‌ها
for d in list(split_image_dirs.values()) + list(split_label_dirs.values()):
    os.makedirs(d, exist_ok=True)

# -----------------------------
# جمع‌آوری فایل‌های معتبر
# -----------------------------
valid_files = []

for file_name in os.listdir(images_dir):
    file_path = os.path.join(images_dir, file_name)

    if not os.path.isfile(file_path):
        continue

    base, ext = os.path.splitext(file_name)
    if ext.lower() not in image_exts:
        continue

    label_path = os.path.join(labels_dir, base + ".txt")
    if os.path.exists(label_path):
        valid_files.append((file_name, base + ".txt"))
    else:
        print(f"[WARNING] Label not found for image: {file_name}")

if len(valid_files) == 0:
    raise ValueError("No valid image-label pairs found.")

print(f"Total valid pairs found: {len(valid_files)}")

# -----------------------------
# شافل و تقسیم
# -----------------------------
random.shuffle(valid_files)

n_total = len(valid_files)
n_train = int(n_total * train_ratio)
n_val = int(n_total * val_ratio)
n_test = n_total - n_train - n_val

train_files = valid_files[:n_train]
val_files = valid_files[n_train:n_train + n_val]
test_files = valid_files[n_train + n_val:]

print(f"Train: {len(train_files)}")
print(f"Val:   {len(val_files)}")
print(f"Test:  {len(test_files)}")

# -----------------------------
# تابع کپی فایل‌ها
# -----------------------------
def copy_files(file_pairs, split_name):
    for img_name, lbl_name in file_pairs:
        src_img = os.path.join(images_dir, img_name)
        src_lbl = os.path.join(labels_dir, lbl_name)

        dst_img = os.path.join(split_image_dirs[split_name], img_name)
        dst_lbl = os.path.join(split_label_dirs[split_name], lbl_name)

        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)

# -----------------------------
# کپی به پوشه‌های split
# -----------------------------
copy_files(train_files, "train")
copy_files(val_files, "val")
copy_files(test_files, "test")

print("Dataset split completed successfully.")

# -----------------------------
# ساخت فایل data.yaml
# -----------------------------
yaml_content = f"""path: {os.path.abspath(dataset_root)}
train: images/train
val: images/val
test: images/test

nc: {len(class_names)}
names: {class_names}
"""

yaml_path = os.path.join(dataset_root, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(yaml_content)

print(f"data.yaml created at: {yaml_path}")
