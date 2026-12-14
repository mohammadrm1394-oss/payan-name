# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 10:40:33 2026

@author: Mohammad
"""

from argparse import ArgumentParser
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    parser = ArgumentParser(description="Detect panels in a thermal image or folder.")
    parser.add_argument("--weights", type=Path, default=here / "runs/detect/train-4/weights/best.pt")
    parser.add_argument(
        "--source", type=Path,
        default=here.parent / "dataset/New folder (5)/dataset_1/images/084R.jpg",
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Model weights not found: {args.weights}")
    if not args.source.exists():
        parser.error(f"Input not found: {args.source}")

    from ultralytics import YOLO

    YOLO(str(args.weights)).predict(
        source=str(args.source), imgsz=128, conf=0.25, save=True,
        project=str(here / "runs" / "detect"), name="predict",
    )


if __name__ == "__main__":
    main()
