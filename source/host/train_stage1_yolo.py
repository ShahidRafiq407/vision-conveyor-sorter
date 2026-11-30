"""
=============================================================================
 STAGE 1 TRAINING: YOLOv8n BELT OBJECT DETECTOR (NVIDIA GPU)
=============================================================================
 Trains a fast, ultra-high-recall YOLOv8n detector on all 926 dual-camera
 frames so live inference locks tightly onto the white 3D-printed part on
 the conveyor belt while ignoring background clutter, rails, and hands.
 Saves best weights to: models/stage1_yolo_detector.pt
=============================================================================
"""

import os
import shutil
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(BASE_DIR, "training_data", "stage1_yolo", "data.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RUNS_DIR = os.path.join(BASE_DIR, "runs_train")


def train_stage1() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 74)
    print(f" STAGE 1: TRAINING YOLOv8n BELT DETECTOR ON DEVICE: {device}")
    if torch.cuda.is_available():
        print(f" GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 74 + "\n")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=DATA_YAML,
        epochs=40,
        imgsz=640,
        batch=8,
        device=device,
        workers=2,
        patience=12,
        amp=True,
        project=RUNS_DIR,
        name="stage1_yolo_detector",
        exist_ok=True,
        # Augmentations tailored to conveyor belt (never upside down!)
        hsv_h=0.01,
        hsv_s=0.15,
        hsv_v=0.25,
        degrees=8.0,
        translate=0.12,
        scale=0.25,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.4,
        close_mosaic=10,
        seed=42,
        verbose=True,
    )

    best_pt = os.path.join(RUNS_DIR, "stage1_yolo_detector", "weights", "best.pt")
    out_pt = os.path.join(MODELS_DIR, "stage1_yolo_detector.pt")
    shutil.copy2(best_pt, out_pt)

    # Validate final exported model
    val_model = YOLO(out_pt)
    metrics = val_model.val(data=DATA_YAML, imgsz=640, device=device, verbose=False)
    print("\n" + "=" * 74)
    print(" STAGE 1 YOLOv8n DETECTOR COMPLETE!")
    print(f" Saved Model : {out_pt}")
    print(f" Precision   : {metrics.box.mp * 100:.2f}%")
    print(f" Recall      : {metrics.box.mr * 100:.2f}%")
    print(f" mAP@50      : {metrics.box.map50 * 100:.2f}%")
    print(f" mAP@50-95   : {metrics.box.map * 100:.2f}%")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    train_stage1()
