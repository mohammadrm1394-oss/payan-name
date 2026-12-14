# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 12:36:59 2026

@author: Mohammad
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = ArgumentParser(description="Train the photovoltaic panel detector.")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("panel_data.yaml"))
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("yolov8n.pt"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import yaml
    from ultralytics import YOLO

    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    dataset = (args.data.resolve().parent / config["path"]).resolve()
    if not (dataset / config["train"]).is_dir() or not (dataset / config["val"]).is_dir():
        parser.error(f"Training or validation images not found under {dataset}")
    config["path"] = str(dataset)

    with TemporaryDirectory() as temporary:
        local_config = Path(temporary) / "panel_data.yaml"
        local_config.write_text(yaml.safe_dump(config), encoding="utf-8")
        YOLO(str(args.weights)).train(
            data=str(local_config), epochs=100, imgsz=128, batch=16,
            device=args.device, workers=4,
            project=str(Path(__file__).resolve().parent / "runs" / "detect"),
            name="train",
        )


if __name__ == "__main__":
    main()
