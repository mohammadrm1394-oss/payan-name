# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 12:27:51 2026

@author: Mohammad
"""

import os
from pathlib import Path

dataset_path = str(Path(__file__).resolve().parents[1] / "dataset/New folder/PVF-10/PVF_10_112x112/test")

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        num_images = len(os.listdir(class_path))
        print(f"{class_name}: {num_images} images")
