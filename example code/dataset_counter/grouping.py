# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 12:39:42 2026

@author: Mohammad
"""
import os
from pathlib import Path


import shutil

# source_train = r"D:\DARSI\payan-name\dataset\New folder\PVF-10\PVF_10_112x112\test"
# target_train = r"D:\DARSI\payan-name\dataset\New folder\PVF-10\PVF_10_112x112\g_test"


dataset_path = str(Path(__file__).resolve().parents[1] / "dataset/New folder/PVF-10/PVF_10_112x112/g_train")

total = 0

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        count = len(os.listdir(class_path))
        total += count
        print(f"{class_name} : {count}")

print("-----------------------")
print(f"Total images in training path : {total}")

dataset_path = str(Path(__file__).resolve().parents[1] / "dataset/New folder/PVF-10/PVF_10_112x112/g_test")

total = 0

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        count = len(os.listdir(class_path))
        total += count
        print(f"{class_name} : {count}")

print("-----------------------")
print(f"Total images in test path : {total}")
# mapping = {
#     "bottom dirt": "surface",
#     "break": "surface",
#     "debris cover": "surface",
#     "shadow": "surface",

#     "junction box heat": "thermal",
#     "hot cell": "thermal",

#     "short circuit panel": "electrical",
#     "string short circuit": "electrical",
#     "substring open circuit": "electrical",

#     "healthy panel": "healthy"
# }

# for class_name in os.listdir(source_train):

#     src = os.path.join(source_train, class_name)

    # حذف شماره اول فولدر
#     clean_name = class_name[2:].strip().lower()

#     if clean_name in mapping:

#         new_class = mapping[clean_name]
#         dst = os.path.join(target_train, new_class)

#         os.makedirs(dst, exist_ok=True)

#         for file in os.listdir(src):
#             shutil.copy(
#                 os.path.join(src, file),
#                 os.path.join(dst, file)
#             )

#         print(f"{class_name} -> {new_class}")

#     else:
#         print(f"No mapping for {class_name}")

