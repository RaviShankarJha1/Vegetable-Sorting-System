import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv10m on a local YOLO detection dataset")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--weights", default="yolov10m.pt")
    parser.add_argument("--device", default="0", help="CUDA index or cpu")
    args = parser.parse_args()
    spec = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    names = spec["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    expected = Path(__file__).with_name("classes.txt").read_text().splitlines()
    if names != expected:
        parser.error("Dataset class order must match classes.txt. Check annotation IDs before training.")
    model = YOLO(args.weights)
    model.train(
        data=str(args.data.resolve()),
        epochs=15,
        imgsz=512,
        batch=16,
        workers=4,
        device=args.device,

        cache=False,

        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,

        degrees=5.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,

        fliplr=0.5,
        flipud=0.0,

        mosaic=1.0,
        mixup=0.2,

        close_mosaic=10,

        optimizer="auto",
        lr0=0.0005,

        patience=10
    )

if __name__ == "__main__":
    main()
