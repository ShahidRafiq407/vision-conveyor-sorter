"""
=============================================================================
 STAGE 2 TRAINING: 360-DEGREE SIAMESE DUAL-VIEW CLASSIFIER (NVIDIA GPU)
=============================================================================
 Architecture: DualView360Net (Pretrained ConvNeXt-Tiny shared backbone)
   - Takes BOTH letterboxed 224x224 crops (Cam 1 + Cam 2) simultaneously!
   - Preserves 100% true 1:1 shape proportions (never stretches Rectangle!)
   - Order-invariant Symmetric Fusion: [max(f1, f2), mean(f1, f2), |f1 - f2|]
     -> max() catches any single-side defect regardless of which camera sees it!
     -> mean() captures global 3D shape across all 4 sides + top!
     -> |f1 - f2| highlights asymmetry between front & back views!
   - Trains on all 12 fine-grained classes -> maps 01..04 to 4 OK Sorting
     Servos and 05..12 to DEFECT (Reject Box) with zero hidden-side blind spot!

 Saves best model checkpoint to: models/stage2_multiview_360.pt
 Saves visual evaluation report: models/stage2_evaluation_report.png
=============================================================================
"""

import json
import os
import random
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE2_ROOT = os.path.join(BASE_DIR, "training_data", "stage2_multiview")
MANIFEST_PATH = os.path.join(STAGE2_ROOT, "split_manifest.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_OUT_PATH = os.path.join(MODELS_DIR, "stage2_multiview_360.pt")
REPORT_IMG_PATH = os.path.join(MODELS_DIR, "stage2_evaluation_report.png")
METRICS_JSON_PATH = os.path.join(MODELS_DIR, "stage2_metrics.json")

IMG_SIZE = 224
EPOCHS = 55
BATCH_SIZE = 8
SEED = 42

SORT_CLASSES = ["SQUARE_OK", "RECTANGLE_OK", "CYLINDER_OK", "TRIANGLE_OK", "DEFECT"]


def map_12_to_sort_idx(class_id_12: int) -> int:
    """Maps fine-grained classes (0..3 OK, 12=Tower Rectangle OK -> 1, 4..11 DEFECT -> 4) -> 5 sorting bins (0..4)."""
    if class_id_12 == 12:
        return 1
    return class_id_12 if class_id_12 < 4 else 4


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DualView360Net(nn.Module):
    """Siamese Dual-View 360-degree network with symmetric [max, mean, |diff|] fusion."""

    def __init__(self, num_classes: int = 12, pretrained: bool = True):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        feat_dim = backbone.classifier[2].in_features  # 768
        backbone.classifier = nn.Sequential(
            backbone.classifier[0],  # LayerNorm2d
            backbone.classifier[1],  # Flatten
        )
        self.encoder = backbone
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 3),
            nn.Dropout(0.35),
            nn.Linear(feat_dim * 3, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # Stack both views into one batch for fast parallel GPU execution
        b = x1.shape[0]
        both = torch.cat([x1, x2], dim=0)
        feats = self.encoder(both)
        f1, f2 = feats[:b], feats[b:]

        f_max = torch.maximum(f1, f2)
        f_mean = 0.5 * (f1 + f2)
        f_diff = torch.abs(f1 - f2)
        fused = torch.cat([f_max, f_mean, f_diff], dim=1)
        return self.head(fused)


class DualViewDataset(Dataset):
    def __init__(self, records: List[Dict], root_dir: str, is_train: bool = True):
        self.records = records
        self.root_dir = root_dir
        self.is_train = is_train

        if is_train:
            # Aspect-ratio-preserving augmentations (NO RandomResizedCrop that cuts off defects!)
            self.tfm = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=10,
                    translate=(0.06, 0.06),
                    scale=(0.90, 1.08),
                    fill=0,
                ),
                transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.10),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tfm = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        p1 = os.path.join(self.root_dir, rec["cam1_crop"])
        p2 = os.path.join(self.root_dir, rec["cam2_crop"])

        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")

        # 50% symmetric view swap during training (effectively doubles 360-deg coverage!)
        if self.is_train and random.random() < 0.5:
            img1, img2 = img2, img1

        t1 = self.tfm(img1)
        t2 = self.tfm(img2)
        return t1, t2, int(rec["class_id"])


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, float, List[int], List[int], List[float]]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    confs: List[float] = []

    with torch.no_grad():
        for x1, x2, labels in loader:
            x1, x2 = x1.to(device), x2.to(device)
            # Test-Time Augmentation: average normal + flipped views for ultra-stable prediction
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits1 = model(x1, x2)
                logits2 = model(torch.flip(x1, dims=[3]), torch.flip(x2, dims=[3]))
                probs = 0.5 * (torch.softmax(logits1, dim=1) + torch.softmax(logits2, dim=1))
            max_p, preds = torch.max(probs, dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())
            confs.extend(max_p.cpu().tolist())

    acc_12 = 100.0 * sum(a == b for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    acc_5 = 100.0 * sum(
        map_12_to_sort_idx(a) == map_12_to_sort_idx(b) for a, b in zip(y_true, y_pred)
    ) / max(1, len(y_true))
    return acc_12, acc_5, y_true, y_pred, confs


def save_evaluation_plots(
    history: Dict[str, List[float]],
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
) -> Dict:
    # Build 12x12 and 5x5 confusion matrices
    cm12 = np.zeros((12, 12), dtype=int)
    cm5 = np.zeros((5, 5), dtype=int)
    false_pass = 0
    false_reject = 0
    total_defects = 0
    total_ok = 0

    for yt, yp in zip(y_true, y_pred):
        cm12[yt, yp] += 1
        st, sp = map_12_to_sort_idx(yt), map_12_to_sort_idx(yp)
        cm5[st, sp] += 1
        if st == 4:
            total_defects += 1
            if sp < 4:
                false_pass += 1
        else:
            total_ok += 1
            if sp == 4:
                false_reject += 1

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Plot 1: Training Curves
    epochs_x = range(1, len(history["val_acc5"]) + 1)
    axes[0].plot(epochs_x, history["val_acc5"], label="Val 5-Class Sort Acc (%)", color="green", linewidth=2.2)
    axes[0].plot(epochs_x, history["val_acc12"], label="Val 12-Class Fine Acc (%)", color="blue", linewidth=1.8)
    axes[0].plot(epochs_x, history["train_acc12"], label="Train 12-Class Acc (%)", color="orange", linestyle="--")
    axes[0].set_title("Stage 2 Training Progress (360-Deg Dual-View)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 103)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Plot 2: 5-Class Conveyor Sorting Confusion Matrix
    im5 = axes[1].imshow(cm5, cmap="Greens")
    axes[1].set_title("5-Class Sorting Confusion Matrix (Val)")
    axes[1].set_xticks(range(5))
    axes[1].set_yticks(range(5))
    axes[1].set_xticklabels(SORT_CLASSES, rotation=30, ha="right", fontsize=9)
    axes[1].set_yticklabels(SORT_CLASSES, fontsize=9)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    for i in range(5):
        for j in range(5):
            axes[1].text(j, i, str(cm5[i, j]), ha="center", va="center",
                         color="white" if cm5[i, j] > cm5.max() * 0.5 else "black", fontweight="bold")

    # Plot 3: 12-Class Fine-Grained Confusion Matrix
    short_names = [f"{i+1:02d}_{n.split('_')[1][:4]}_{'OK' if i<4 else 'DF'}" for i, n in enumerate(class_names)]
    im12 = axes[2].imshow(cm12, cmap="Blues")
    axes[2].set_title("12-Class Fine-Grained Confusion Matrix (Val)")
    axes[2].set_xticks(range(12))
    axes[2].set_yticks(range(12))
    axes[2].set_xticklabels(short_names, rotation=45, ha="right", fontsize=7)
    axes[2].set_yticklabels(short_names, fontsize=7)
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")
    for i in range(12):
        for j in range(12):
            if cm12[i, j] > 0:
                axes[2].text(j, i, str(cm12[i, j]), ha="center", va="center",
                             color="white" if cm12[i, j] > cm12.max() * 0.5 else "black", fontsize=7)

    plt.tight_layout()
    plt.savefig(REPORT_IMG_PATH, dpi=150)
    plt.close(fig)

    return {
        "val_samples": len(y_true),
        "val_ok_samples": total_ok,
        "val_defect_samples": total_defects,
        "false_passes": false_pass,
        "false_rejects": false_reject,
        "cm5": cm5.tolist(),
        "cm12": cm12.tolist(),
    }


def train_stage2() -> None:
    seed_everything(SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    class_names = manifest["classes"]
    train_ds = DualViewDataset(manifest["train"], STAGE2_ROOT, is_train=True)
    val_ds = DualViewDataset(manifest["val"], STAGE2_ROOT, is_train=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 74)
    print(f" STAGE 2: TRAINING 360-DEG DUAL-VIEW CLASSIFIER (ConvNeXt-Tiny) ON {device}")
    if device.type == "cuda":
        print(f" GPU: {torch.cuda.get_device_name(0)}")
    print(f" Train Pairs: {len(train_ds)} | Val Pairs: {len(val_ds)} | Classes: {len(class_names)}")
    print("=" * 74 + "\n")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = DualView360Net(num_classes=len(class_names), pretrained=True).to(device)

    # Differential learning rate: gentle fine-tuning of pretrained ConvNeXt + faster fusion head
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 1.2e-4, "weight_decay": 1e-2},
            {"params": model.head.parameters(), "lr": 6.0e-4, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_acc5 = 0.0
    best_acc12 = 0.0
    best_epoch = 0
    history = {"train_loss": [], "train_acc12": [], "val_acc12": [], "val_acc5": []}

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x1, x2, labels in train_loader:
            x1, x2, labels = x1.to(device), x2.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x1, x2)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        train_loss = running_loss / max(1, total)
        train_acc = 100.0 * correct / max(1, total)
        val_acc12, val_acc5, _, _, _ = evaluate(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc12"].append(train_acc)
        history["val_acc12"].append(val_acc12)
        history["val_acc5"].append(val_acc5)

        # Composite score prioritizes 5-class sorting accuracy AND 12-class precision
        comp_score = 0.65 * val_acc5 + 0.35 * val_acc12
        marker = ""
        if comp_score >= best_score:
            best_score = comp_score
            best_acc5 = val_acc5
            best_acc12 = val_acc12
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "sort_classes": SORT_CLASSES,
                    "img_size": IMG_SIZE,
                    "backbone": "convnext_tiny",
                    "best_val_acc5": best_acc5,
                    "best_val_acc12": best_acc12,
                    "best_epoch": best_epoch,
                },
                MODEL_OUT_PATH,
            )
            marker = "  <-- BEST SAVED"

        if epoch == 1 or epoch % 5 == 0 or marker:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | Loss: {train_loss:.4f} | "
                f"Train12: {train_acc:5.1f}% | Val12: {val_acc12:5.1f}% | Val5-Sort: {val_acc5:5.1f}%{marker}"
            )

    elapsed = time.time() - t0

    # Reload best checkpoint for final unbiased report
    ckpt = torch.load(MODEL_OUT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    final_acc12, final_acc5, y_true, y_pred, confs = evaluate(model, val_loader, device)
    report_stats = save_evaluation_plots(history, y_true, y_pred, class_names)
    report_stats.update({
        "best_epoch": best_epoch,
        "val_acc5_sort": round(final_acc5, 2),
        "val_acc12_fine": round(final_acc12, 2),
        "avg_confidence": round(100.0 * float(np.mean(confs)), 2),
        "train_seconds": round(elapsed, 1),
    })

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as mf:
        json.dump(report_stats, mf, indent=2)

    print("\n" + "=" * 74)
    print(" STAGE 2 360-DEG DUAL-VIEW CLASSIFIER COMPLETE!")
    print(f" Training Time          : {elapsed:.1f} sec")
    print(f" Best Epoch             : {best_epoch}/{EPOCHS}")
    print(f" 5-Class Sorting Acc    : {final_acc5:.2f}%  (Square/Rect/Cyl/Tri OK vs DEFECT)")
    print(f" 12-Class Fine Acc      : {final_acc12:.2f}%  (Exact Defect Subtype Identification)")
    print(f" False Passes (Bad->OK) : {report_stats['false_passes']} / {report_stats['val_defect_samples']}")
    print(f" False Rejects (OK->Bad): {report_stats['false_rejects']} / {report_stats['val_ok_samples']}")
    print(f" Saved Model            : {MODEL_OUT_PATH}")
    print(f" Evaluation Plot        : {REPORT_IMG_PATH}")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    train_stage2()
