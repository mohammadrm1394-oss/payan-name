# -*- coding: utf-8 -*-
"""
Created on Thu Jul  2 10:32:38 2026

@author: Mohammad
"""

import cv2
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


image = cv2.imread(str(Path(__file__).resolve().parents[1] / 'dataset/New folder (5)/dataset_1/images/panel/panel_0.png'))


gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

ys, xs = np.where(gray > 10)

print(ys)
print(xs)
# cv2.imshow("image", image)
# cv2.waitKey()
# cv2.destroyAllWindows()
