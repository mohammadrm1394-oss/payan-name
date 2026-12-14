

# # # -*- coding: utf-8 -*-
# # """
# # Created on Tue Jun 30 11:00:41 2026

# # @author: Mohammad
# # """

# # import cv2
# # import numpy as np
# # import matplotlib.pyplot as plt
# # import time

# # # --- شروع ثبت زمان ---
# # start_time = time.time()

# # # بارگذاری و تغییر سایز تصویر
# # img = cv2.imread(r"D:\DARSI\payan-name\dataset\New folder (5)\dataset_1\images\023R.jpg")
# # img = cv2.resize(img, None, fx=0.7, fy=0.7)

# # # تبدیل به مقیاس خاکستری
# # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # # ۱. بهبود کنتراست محلی با CLAHE
# # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
# # enhanced = clahe.apply(gray)

# # # ۲. تقویت مرزها و لبه‌های پنل (Unsharp Masking)
# # # با کم کردن نسخه بلور شده از تصویر اصلی، لبه‌های تیز و مرزهای تاریک بین پنل‌ها تقویت می‌شوند
# # gaussian_blur = cv2.GaussianBlur(enhanced, (5, 5), 1.5)
# # sharpened = cv2.addWeighted(enhanced, 1.8, gaussian_blur, -0.8, 0)

# # # ۳. نرم‌سازی ملایم برای کنترل نویزهای ریز ایجاد شده در مرحله تقویت لبه
# # blurred = cv2.GaussianBlur(sharpened, (1, 1), 0)

# # # ۴. آستانه‌گذاری اتوماتیک OTSU
# # # به دلیل تقویت لبه، اکنون مرزهای مشکی بین پنل‌ها بهتر حفظ می‌شوند
# # _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# # # نکته: اگر در خروجی پنل‌ها سیاه و پس‌زمینه سفید شد، خط زیر را فعال کنید:
# # # thresh = cv2.bitwise_not(thresh)

# # # ۵. فرسایش (Erosion) سبک برای بریدن اتصالات نازک باقیمانده بین پنل‌ها
# # kernel_erode = np.ones((7, 7), np.uint8)
# # separated = cv2.erode(thresh, kernel_erode, iterations=1)

# # # ۶. عملیات مورفولوژیک Opening برای حذف نویزهای سفید محیطی
# # kernel_open = np.ones((3, 3), np.uint8)
# # processed = cv2.morphologyEx(separated, cv2.MORPH_OPEN, kernel_open, iterations=1)

# # # ۷. پیدا کردن کانتورها
# # contours, _ = cv2.findContours(processed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

# # result = img.copy()

# # for cnt in contours:
# #     area = cv2.contourArea(cnt)

    # فیلتر مساحت برای حذف نویزها
# #     if area < 300: 
# #         continue

# #     x, y, w, h = cv2.boundingRect(cnt)
    
    # فیلتر نسبت ابعاد
# #     aspect_ratio = float(w) / h
    
    # فیلتر میزان پر بودن مستطیل (Extent)
# #     rect_area = w * h
# #     extent = area / float(rect_area)

    # بررسی معیارهای هندسی پنل خورشیدی
# #     if 0.1 < aspect_ratio < 1.4 and extent > 0.6:
# #         cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

# # # --- پایان ثبت زمان ---
# # end_time = time.time()
# # processing_time = (end_time - start_time) * 1000

# # print(f"سرعت پردازش برای این تصویر: {processing_time:.2f} میلی‌ثانیه")

# # # نمایش خروجی مراحل مختلف جهت تحلیل
# # plt.figure(figsize=(18, 10))

# # plt.subplot(2, 3, 1)
# # plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
# # plt.title("1. Original Input")
# # plt.axis("off")

# # plt.subplot(2, 3, 2)
# # plt.imshow(enhanced, cmap="gray")
# # plt.title("2. After CLAHE")
# # plt.axis("off")

# # plt.subplot(2, 3, 3)
# # plt.imshow(sharpened, cmap="gray")
# # plt.title("3. Edge Enhanced (Sharpened)")
# # plt.axis("off")

# # plt.subplot(2, 3, 4)
# # plt.imshow(thresh, cmap="gray")
# # plt.title("4. Thresholded (Otsu)")
# # plt.axis("off")

# # plt.subplot(2, 3, 5)
# # plt.imshow(processed, cmap="gray")
# # plt.title("5. Morphological Processed")
# # plt.axis("off")

# # plt.subplot(2, 3, 6)
# # plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
# # plt.title("6. Detected Panels")
# # plt.axis("off")

# # plt.tight_layout()
# # plt.show()





# # -*- coding: utf-8 -*-
# """
# Stage 1: PV Panel Localization + Auto Crop
# @author: Mohammad
# """

# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# import time
# import os
# import csv



# def pvf10_style_resize(panel, canvas_size=112, target_width=63, cmap=cv2.COLORMAP_HOT):
#     """
#     Returns:
#         canvas_color: (112,112,3) uint8  -> after applying colormap
#         canvas_gray : (112,112)   uint8  -> padded grayscale before colormap
#     """

#     # 1) ensure grayscale
#     if len(panel.shape) == 3:
#         panel_gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
#     else:
#         panel_gray = panel.copy()

#     h, w = panel_gray.shape[:2]
#     if w == 0 or h == 0:
#         # safety fallback (shouldn't happen if crop is valid)
#         canvas_gray = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
#         canvas_color = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
#         return canvas_color, canvas_gray

#     # 2) compute scale (width-first, then clamp by height)
#     scale = target_width / w
#     new_w = max(1, int(round(w * scale)))
#     new_h = max(1, int(round(h * scale)))

#     if new_h > canvas_size:
#         scale = canvas_size / h
#         new_w = max(1, int(round(w * scale)))
#         new_h = max(1, int(round(h * scale)))

#     # 3) resize grayscale
#     resized_gray = cv2.resize(panel_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

#     # 4) letterbox into grayscale canvas
#     canvas_gray = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
#     x_offset = (canvas_size - new_w) // 2
#     y_offset = (canvas_size - new_h) // 2
#     canvas_gray[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_gray

#     # 5) apply colormap on the final padded grayscale (important!)
#     canvas_color = cv2.applyColorMap(canvas_gray, cmap)

#     return canvas_color, canvas_gray
 



# def gentle_enhance_panel(image_input):
    # ۱. تبدیل به خاکستری (اگر رنگی است)
#     if len(image_input.shape) == 3:
#         gray = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
#     else:
#         gray = image_input.copy()

    # ۲. نرمال‌سازی ضروری (Min-Max Scaling)
    # این کار باعث می‌شود سیاه‌ترین نقطه ۰ و روشن‌ترین ۲۵۵ شود
    # و از "سفید شدن" کل تصویر جلوگیری می‌کند.
#     normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

#     # ۳. CLAHE بسیار ملایم
#     # clipLimit را پایین آورده‌ایم (1.2) تا نویز و سفیدی کاذب ایجاد نشود
#     clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
#     enhanced = clahe.apply(normalized)

#     return enhanced






# # مسیر ذخیره پنل‌ها
# output_dir = r"D:\DARSI\payan-name\dataset\New folder (5)\dataset_1\images\panel"
# os.makedirs(output_dir, exist_ok=True)

# # فایل CSV برای ذخیره مختصات
# csv_file = open("panel_coordinates.csv", "w", newline="")
# csv_writer = csv.writer(csv_file)
# csv_writer.writerow(["panel_id", "x", "y", "w", "h"])

# panel_id = 0

# start_time = time.time()

# img = cv2.imread(r"D:\DARSI\payan-name\dataset\New folder (5)\dataset_1\images\084R.jpg")
# img = cv2.resize(img, None, fx=0.7, fy=0.7)

# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # CLAHE
# clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
# enhanced = clahe.apply(gray)

# # Unsharp Masking
# gaussian_blur = cv2.GaussianBlur(enhanced, (5, 5), 1.5)
# sharpened = cv2.addWeighted(enhanced, 1.8, gaussian_blur, -0.8, 0)



# # Blur
# blurred = cv2.GaussianBlur(sharpened, (1,1), 0)
# blurred_2 = cv2.GaussianBlur(sharpened, (3,3), 0)
# # Threshold
# _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# # Erosion
# kernel_erode = np.ones((11,11), np.uint8)
# separated = cv2.erode(thresh, kernel_erode, iterations=1)

# # Opening
# kernel_open = np.ones((3,3), np.uint8)
# processed = cv2.morphologyEx(separated, cv2.MORPH_OPEN, kernel_open)

# # Contours
# contours, _ = cv2.findContours(processed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

# #result = img.copy()

# result = sharpened.copy()

# valid_boxes = []

# # -------- مرحله 1 : فیلتر کانتورها --------

# for cnt in contours:

#     area = cv2.contourArea(cnt)
#     if area < 300:
#         continue

#     x,y,w,h = cv2.boundingRect(cnt)

#     aspect_ratio = float(w)/h
#     rect_area = w*h
#     extent = area/rect_area

#     if 0.1 < aspect_ratio < 0.6 and extent > 0.1:
#         valid_boxes.append((x,y,w,h))


# if len(valid_boxes) == 0:
#     print("No panels detected")
#     exit()


# # -------- پیدا کردن بزرگ‌ترین پنل --------

# max_w = max([b[2] for b in valid_boxes])
# max_h = max([b[3] for b in valid_boxes])

# print("Max panel size:", max_w, max_h)


# # -------- مرحله 2 : Crop با Padding --------

# for (x,y,w,h) in valid_boxes:

#     cx = x + w//2
#     cy = y + h//2

#     pad_x = int(((max_w - w)//2) * 1)
#     pad_y = int(((max_h - h)//2) * 1)
    
#     margin = 0.15   # 20%

#     pad_x_margin = int(max_w * margin)
#     pad_y_margin = int(max_h * margin)


#     x1_m = max(cx - (w//2 + pad_x_margin), 0)
#     y1_m = max(cy - (h//2 + pad_y_margin), 0)

#     x2_m = min(cx + (w//2 + pad_x_margin), img.shape[1])
#     y2_m = min(cy + (h//2 + pad_y_margin), img.shape[0])
        
        
#     x1 = max(cx - (w//2 + pad_x), 0)
#     y1 = max(cy - (h//2 + pad_y), 0)

#     x2 = min(cx + (w//2 + pad_x), img.shape[1])
#     y2 = min(cy + (h//2 + pad_y), img.shape[0])

#     cv2.rectangle(result,(x1,y1),(x2,y2),(0,255,0),2)

#    # panel_crop = img[y1_m:y2_m, x1_m:x2_m]
#     panel_crop = blurred_2[y1_m:y2_m, x1_m:x2_m]
#   #  panel_crop = cv2.resize(panel_crop,(112,112))
#     panel_color, panel_gray = pvf10_style_resize(panel_crop)

# # مسیرها (مثال)
#     filename_color = f"{output_dir}/panel_{panel_id}.png"
#     filename_gray  = f"{output_dir}/panel_{panel_id}_gray.png"

#     cv2.imwrite(filename_color, panel_color)
#     cv2.imwrite(filename_gray, panel_gray)


#     csv_writer.writerow([panel_id,x1_m,y1_m,x2_m-x1_m,y2_m-y1_m])


#     panel_id += 1



# csv_file.close()

# end_time = time.time()
# processing_time = (end_time - start_time)*1000

# print("Panels saved:",panel_id)
# print(f"Processing time: {processing_time:.2f} ms")

# # نمایش مراحل
# plt.figure(figsize=(18,10))

# plt.subplot(2,3,1)
# plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
# plt.title("Original")

# plt.subplot(2,3,2)
# plt.imshow(enhanced,cmap="gray")
# plt.title("CLAHE")

# plt.subplot(2,3,3)
# plt.imshow(sharpened,cmap="gray")
# plt.title("Sharpened")

# plt.subplot(2,3,4)
# plt.imshow(thresh,cmap="gray")
# plt.title("Threshold")

# plt.subplot(2,3,5)
# plt.imshow(processed,cmap="gray")
# plt.title("Processed")

# plt.subplot(2,3,6)
# plt.imshow(cv2.cvtColor(result,cv2.COLOR_BGR2RGB))
# plt.title("Detected Panels")

# plt.tight_layout()
# plt.show()















# -*- coding: utf-8 -*-
"""
Stage 1: PV Panel Localization + Auto Crop
@author: Mohammad
"""

import cv2
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import time
import os
import csv



def pvf10_style_resize(panel, canvas_size=112, target_width=63, cmap=cv2.COLORMAP_HOT):
    """
    Returns:
        canvas_color: (112,112,3) uint8  -> after applying colormap
        canvas_gray : (112,112)   uint8  -> padded grayscale before colormap
    """

    # 1) ensure grayscale
    if len(panel.shape) == 3:
        panel_gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    else:
        panel_gray = panel.copy()

    h, w = panel_gray.shape[:2]
    if w == 0 or h == 0:
        # safety fallback (shouldn't happen if crop is valid)
        canvas_gray = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        canvas_color = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
        return canvas_color, canvas_gray

    # 2) compute scale (width-first, then clamp by height)
    scale = target_width / w
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    if new_h > canvas_size:
        scale = canvas_size / h
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

    # 3) resize grayscale
    resized_gray = cv2.resize(panel_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 4) letterbox into grayscale canvas
    canvas_gray = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    x_offset = (canvas_size - new_w) // 2
    y_offset = (canvas_size - new_h) // 2
    canvas_gray[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_gray

    # 5) apply colormap on the final padded grayscale (important!)
    canvas_color = cv2.applyColorMap(canvas_gray, cmap)

    return canvas_color, canvas_gray
 

def find_grid_lines(image, min_line_len=100, gap=20):
    """
    استخراج خطوط عمودی و افقی و ادغام خطوط نزدیک به هم
    """
    edges = cv2.Canny(image, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                            minLineLength=min_line_len, maxLineGap=10)
    
    vert_lines = []
    horiz_lines = []
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # تشخیص عمودی: اختلاف x کم، طول y زیاد
            if abs(x1 - x2) < 10:
                vert_lines.append(np.mean([x1, x2]))
            # تشخیص افقی: اختلاف y کم، طول x زیاد
            elif abs(y1 - y2) < 10:
                horiz_lines.append(np.mean([y1, y2]))

    # خوشه‌بندی (ادغام خطوط نزدیک)
    def cluster_coords(coords, threshold=gap):
        if not coords: return []
        coords = sorted(coords)
        clusters = []
        if coords:
            curr = coords[0]
            for c in coords[1:]:
                if c - curr < threshold: continue
                else:
                    clusters.append(int(curr))
                    curr = c
            clusters.append(int(curr))
        return clusters

    return cluster_coords(vert_lines), cluster_coords(horiz_lines)








# مسیر ذخیره پنل‌ها
output_dir = str(Path(__file__).resolve().parents[0] / "dataset/New folder (5)/dataset_1/images/panel")
os.makedirs(output_dir, exist_ok=True)

# فایل CSV برای ذخیره مختصات
csv_file = open("panel_coordinates.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["panel_id", "x", "y", "w", "h"])

panel_id = 0

start_time = time.time()

img = cv2.imread(str(Path(__file__).resolve().parents[0] / "dataset/New folder (5)/dataset_1/images/084R.jpg"))
img = cv2.resize(img, None, fx=0.7, fy=0.7)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Unsharp Masking
gaussian_blur = cv2.GaussianBlur(enhanced, (5, 5), 1.5)
sharpened = cv2.addWeighted(enhanced, 1.8, gaussian_blur, -0.8, 0)

#############


############

# Blur
blurred = cv2.GaussianBlur(sharpened, (1,1), 0)
blurred_2 = cv2.GaussianBlur(sharpened, (3,3), 0)
# Threshold
_, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Erosion
kernel_erode = np.ones((11,11), np.uint8)
separated = cv2.erode(thresh, kernel_erode, iterations=1)

# Opening
kernel_open = np.ones((3,3), np.uint8)
processed = cv2.morphologyEx(separated, cv2.MORPH_OPEN, kernel_open)

# Contours
contours, _ = cv2.findContours(processed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

result = img.copy()

#result = sharpened.copy()

############################################





################################################

valid_boxes = []

# -------- مرحله 1 : فیلتر کانتورها --------

for cnt in contours:

    area = cv2.contourArea(cnt)
    if area < 300:
        continue

    x,y,w,h = cv2.boundingRect(cnt)

    aspect_ratio = float(w)/h
    rect_area = w*h
    extent = area/rect_area

    if 0.1 < aspect_ratio < 0.6 and extent > 0.1:
        valid_boxes.append((x,y,w,h))


if len(valid_boxes) == 0:
    print("No panels detected")
    exit()


# -------- پیدا کردن بزرگ‌ترین پنل --------

max_w = max([b[2] for b in valid_boxes])
max_h = max([b[3] for b in valid_boxes])

print("Max panel size:", max_w, max_h)


# -------- مرحله 2 : Crop با Padding --------

for (x,y,w,h) in valid_boxes:

    cx = x + w//2
    cy = y + h//2

    pad_x = int(((max_w - w)//2) * 1)
    pad_y = int(((max_h - h)//2) * 1)
    
    margin = 0.15   # 20%

    pad_x_margin = int(max_w * margin)
    pad_y_margin = int(max_h * margin)


    x1_m = max(cx - (w//2 + pad_x_margin), 0)
    y1_m = max(cy - (h//2 + pad_y_margin), 0)

    x2_m = min(cx + (w//2 + pad_x_margin), img.shape[1])
    y2_m = min(cy + (h//2 + pad_y_margin), img.shape[0])
        
        
    x1 = max(cx - (w//2 + pad_x), 0)
    y1 = max(cy - (h//2 + pad_y), 0)

    x2 = min(cx + (w//2 + pad_x), img.shape[1])
    y2 = min(cy + (h//2 + pad_y), img.shape[0])

    cv2.rectangle(result,(x1,y1),(x2,y2),(0,255,0),2)

    ####################################################
    panel_crop = gray[y1_m:y2_m, x1_m:x2_m]
    # panel_crop = cv2.GaussianBlur(panel_crop, (3,3), 0)
    ####################################################

   # panel_crop = img[y1_m:y2_m, x1_m:x2_m]
   # panel_crop = blurred_2[y1_m:y2_m, x1_m:x2_m]
  #  panel_crop = cv2.resize(panel_crop,(112,112))
    panel_color, panel_gray = pvf10_style_resize(panel_crop)

# مسیرها (مثال)
    filename_color = f"{output_dir}/panel_{panel_id}.png"
    filename_gray  = f"{output_dir}/panel_{panel_id}_gray.png"

    cv2.imwrite(filename_color, panel_color)
    cv2.imwrite(filename_gray, panel_gray)


    #csv_writer.writerow([panel_id,x1_m,y1_m,x2_m-x1_m,y2_m-y1_m])
    #csv_writer.writerow([panel_id,x1_m,y1_m,x2_m-x1_m,y2_m-y1_m])

    panel_id += 1



csv_file.close()

end_time = time.time()
processing_time = (end_time - start_time)*1000

print("Panels saved:",panel_id)
print(f"Processing time: {processing_time:.2f} ms")

# نمایش مراحل
plt.figure(figsize=(18,10))

plt.subplot(3,3,1)
plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
plt.title("Original")

plt.subplot(3,3,2)
plt.imshow(enhanced,cmap="gray")
plt.title("CLAHE")

plt.subplot(3,3,3)
plt.imshow(sharpened,cmap="gray")
plt.title("Sharpened")

plt.subplot(3,3,4)
plt.imshow(thresh,cmap="gray")
plt.title("Threshold")

plt.subplot(3,3,5)
plt.imshow(cv2.cvtColor(separated,cv2.COLOR_BGR2RGB))
plt.title("separated")

plt.subplot(3,3,6)
plt.imshow(processed,cmap="gray")
plt.title("Processed")

plt.subplot(3,3,7)
plt.imshow(cv2.cvtColor(result,cv2.COLOR_BGR2RGB))
plt.title("Detected Panels")

plt.subplot(3,3,8)
plt.imshow(cv2.cvtColor(gaussian_blur,cv2.COLOR_BGR2RGB))
plt.title("C1")

plt.subplot(3,3,9)
plt.imshow(cv2.cvtColor(panel_crop,cv2.COLOR_BGR2RGB))
plt.title("C2")

plt.tight_layout()
plt.show()
