# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 10:57:58 2026

@author: Mohammad
"""

import os
from pathlib import Path
import json
import numpy as np
from PIL import Image

def convert_to_yolo_format(image_dir, annotation_dir, output_dir):
    """
    Converts annotations from JSON (polygon format) to YOLO format (bounding boxes).

    Args:
        image_dir (str): Directory containing the original images.
        annotation_dir (str): Directory containing the JSON annotation files.
        output_dir (str): Directory where YOLO format labels will be saved.
    """

    # Create output directories if they don't exist
    output_labels_dir = os.path.join(output_dir, 'labels')
    output_images_dir = os.path.join(output_dir, 'images')
    os.makedirs(output_labels_dir, exist_ok=True)
    os.makedirs(output_images_dir, exist_ok=True)

    # Class ID for panels (assuming 'panel' is class 0)
    # If you have other classes later, this mapping will need to be expanded
    class_map = {'panel': 0}
    panel_class_id = class_map['panel']

    annotation_files = [f for f in os.listdir(annotation_dir) if f.endswith('.json')]

    for annotation_file in annotation_files:
        base_filename = os.path.splitext(annotation_file)[0]
        image_filename = base_filename + '.jpg' # Assuming images are jpg, change if needed
        image_path = os.path.join(image_dir, image_filename)
        annotation_path = os.path.join(annotation_dir, annotation_file)

        if not os.path.exists(image_path):
            print(f"Warning: Image not found for {annotation_file} at {image_path}. Skipping.")
            continue

        try:
            with open(annotation_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"Error reading {annotation_file}: {e}. Skipping.")
            continue

        # Get image dimensions for normalization
        try:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
        except Exception as e:
            print(f"Error opening image {image_path}: {e}. Skipping.")
            continue

        yolo_annotations = []
        if 'instances' in data:
            for instance in data['instances']:
                # Check if it's a defected module
                # Assuming 'panel' is always class 0 and defected_module is used for other classes
                # If 'defected_module' is true, we might need to assign a different class_id later.
                # For now, all are treated as 'panel' (class 0).
                is_defected = instance.get('defected_module', False)

                if is_defected:
                    # Handle defected modules if they have a different class or specific ID
                    # For now, we might skip them or assign them a different class ID if defined
                    # print(f"Skipping detected defected module in {annotation_file}")
                    # continue # Or assign a different class ID if you have one
                    pass # Let's keep them for now and see what happens in Stage 2

                # Extract corners and convert to numpy array
                corners = instance['corners']
                if len(corners) != 4:
                    print(f"Warning: Instance in {annotation_file} does not have 4 corners. Skipping.")
                    continue

                # Convert corners to a numpy array for easier processing
                pts = np.array([[c['x'], c['y']] for c in corners])

                # Ensure coordinates are within image bounds and handle potential negative values
                pts[:, 0] = np.clip(pts[:, 0], 0, img_width - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, img_height - 1)

                # Calculate bounding box from polygon corners
                x_min, y_min = np.min(pts, axis=0)
                x_max, y_max = np.max(pts, axis=0)

                # YOLO format: center_x, center_y, width, height (normalized)
                box_width = x_max - x_min
                box_height = y_max - y_min
                center_x = x_min + box_width / 2
                center_y = y_min + box_height / 2

                # Normalize values
                center_x_norm = center_x / img_width
                center_y_norm = center_y / img_height
                box_width_norm = box_width / img_width
                box_height_norm = box_height / img_height

                # YOLO format: class_id center_x center_y width height
                # For now, all panels are class 0
                yolo_annotation = f"{panel_class_id} {center_x_norm:.6f} {center_y_norm:.6f} {box_width_norm:.6f} {box_height_norm:.6f}"
                yolo_annotations.append(yolo_annotation)

        # Save the YOLO annotation file
        output_label_path = os.path.join(output_labels_dir, base_filename + '.txt')
        with open(output_label_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_annotations))

        # Copy the image to the output images directory
        try:
            import shutil
            shutil.copy(image_path, os.path.join(output_images_dir, image_filename))
        except Exception as e:
            print(f"Error copying image {image_filename}: {e}")

    print(f"Conversion complete. YOLO labels saved in: {output_labels_dir}")
    print(f"Images copied to: {output_images_dir}")

# --- Configuration ---
# !!! IMPORTANT: Update these paths to match your directory structure !!!

# Assuming your JSON annotations are in a folder named 'annotations'
# and your images are in a folder named 'images',
# and you want to output to a folder named 'yolo_dataset'

# Example: If your script is in the root of your project, and 'dataset' folder contains 'images' and 'annotations'
# Adjust these paths as needed based on where your files are located.
# If your files are in the current directory (where you run the script), you can use '.'

# !!! PLEASE UPDATE THESE PATHS !!!
# If your JSON files are in the same directory as your images, you can set annotation_dir = image_dir

# Example paths:
# current_dir = os.getcwd()
# image_folder_name = 'images' # Folder containing .jpg files
# annotation_folder_name = 'annotations' # Folder containing .json files
# output_base_folder = 'yolo_dataset' # Folder where 'labels' and 'images' subfolders will be created

# --- HOW TO USE ---
# 1. Make sure you have 'numpy', 'Pillow' (PIL), and 'shutil' installed.
#    pip install numpy Pillow
# 2. Put your images in a folder (e.g., 'dataset/images').
# 3. Put your JSON annotation files in another folder (e.g., 'dataset/annotations').
#    IMPORTANT: The base filename of the image must match the base filename of its JSON annotation.
#    e.g., '001R.jpg' and '001R.json'
# 4. Set the correct paths for 'image_paths', 'annotation_paths', and 'output_paths' below.
# 5. Run this script.

# Example: If 'images' and 'annotations' folders are in the same directory as the script:
# image_paths = 'images'
# annotation_paths = 'annotations'
# output_paths = 'yolo_dataset'

# Example: If 'images' and 'annotations' are inside a 'dataset' folder in the same directory:
# image_paths = 'dataset/images'
# annotation_paths = 'dataset/annotations'
# output_paths = 'dataset/yolo_dataset'

# !!! DEFINE YOUR ACTUAL PATHS HERE !!!
# For demonstration, let's assume current directory has 'images' and 'annotations' subfolders
# and we want to output to 'yolo_dataset' subfolder.
# IMPORTANT: Ensure these folders exist or the script will create them for output.
# You might need to manually create 'images' and 'annotations' folders if they don't exist yet.
try:
    # Assuming files are in current directory for simplicity in this interactive context
    # In a real project, you'd set specific paths like 'path/to/your/images'
    image_dir_param = str(Path(__file__).resolve().parents[1] / 'dataset/New folder (5)/dataset_1/images') # Directory containing the .jpg files (e.g., 001R.jpg)
    annotation_dir_param = str(Path(__file__).resolve().parents[1] / 'dataset/New folder (5)/dataset_1/annotations') # Directory containing the .json files (e.g., 001R.json)
    output_dir_param = str(Path(__file__).resolve().parents[1] / 'dataset/New folder (5)/dataset_1/output') # Folder for the output 'labels' and 'images' subfolders

    print("Starting conversion. Please ensure image and annotation files are accessible from the current directory or update paths accordingly.")
    convert_to_yolo_format(image_dir_param, annotation_dir_param, output_dir_param)

except Exception as e:
    print(f"An error occurred during script execution: {e}")
    print("Please ensure that you have Pillow and Numpy installed (`pip install Pillow numpy`).")
    print("Also, double-check the paths for image_dir, annotation_dir, and output_dir.")
