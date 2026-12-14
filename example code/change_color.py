# -*- coding: utf-8 -*-
"""
Created on Thu Jul  2 11:27:43 2026

@author: Mohammad
"""


import cv2
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


image = cv2.imread(str(Path(__file__).resolve().parents[0] / 'dataset/New folder/PVF-10/PVF_10_112x112/train/05hot cell/DJI_20230222143440_0576_T_000012.png'))

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


filename = str(Path(__file__).resolve().parents[0] / "dataset/New folder/PVF-10/PVF_10_112x112/train/05hot cell/DJI_20230222143440_0576_T_000012gray.png")
cv2.imwrite(filename,gray)
    
cv2.imshow("gray", gray)
cv2.waitKey()
cv2.destroyAllWindows()
