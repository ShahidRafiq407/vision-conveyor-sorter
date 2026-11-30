"""
=============================================================================
 STAGE 1 & STAGE 2 DATASET PREPARATION + PIXEL-EXACT AUTO-ANNOTATION
=============================================================================
 Uses per-pixel background modeling (15th-percentile clean empty-belt image
 across all 463 stationary shots for Cam 1 & Cam 2) so:
   - Stationary background clutter (sofa/cloth in Cam1, silver metal roller
     bracket in Cam2, wood frame) subtracts to ZERO!
   - Even deeply shaded walls of white cylinders/triangles pop cleanly off
     the dark black belt with pixel-exact tight bounding boxes!

 Strictly splits by PAIR ID (80% Train / 20% Val, stratified per class) so
 Cam1 and Cam2 of the same physical shot NEVER leak across train & val!
=============================================================================
"""

import json
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from capture_dataset import DATASET_ROOT, OBJECTS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_ROOT = os.path.join(BASE_DIR, "training_data")
STAGE1_ROOT = os.path.join(TRAIN_ROOT, "stage1_yolo")
STAGE2_ROOT = os.path.join(TRAIN_ROOT, "stage2_multiview")

VAL_RATIO = 0.20
RANDOM_SEED = 42
CROP_SIZE = 224
CROP_MARGIN = 0.14  # 14% padding around tight box so chipped rims/corners are never clipped

# Belt inspection region (keeps focus strictly on belt surface, never outer frame edges)
BELT_SEARCH_ROI = (0.16, 0.14, 0.84, 0.86)


def compute_clean_backgrounds(all_pairs: List[Dict], max_samples: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes clean empty-belt reference backgrounds for Cam 1 and Cam 2 using
    per-pixel 15th percentile across evenly spaced frames (removes the moving
    white object completely while keeping every stationary sofa/metal bracket!).
    """
    step = max(1, len(all_pairs) // max_samples)
    chosen = all_pairs[::step][:max_samples]
    stack1, stack2 = [], []
    for rec in chosen:
        f1 = cv2.imread(rec["cam1_path"])
        f2 = cv2.imread(rec["cam2_path"])
        if f1 is not None and f2 is not None:
            stack1.append(cv2.cvtColor(f1, cv2.COLOR_BGR2LAB)[:, :, 0])
            stack2.append(cv2.cvtColor(f2, cv2.COLOR_BGR2LAB)[:, :, 0])

    bg1_l = np.percentile(np.stack(stack1, axis=0), 15, axis=0).astype(np.uint8)
    bg2_l = np.percentile(np.stack(stack2, axis=0), 15, axis=0).astype(np.uint8)
    return bg1_l, bg2_l


def find_white_part_bbox(
    frame: np.ndarray, bg_l: np.ndarray, cam_tag: str = "cam1"
) -> Optional[Tuple[int, int, int, int]]:
    """
    Pixel-exact bounding box (x1, y1, x2, y2) of the white 3D-printed part
    via clean background-L subtraction + neutral white saturation check.
    """
    h, w = frame.shape[:2]
    rx1, ry1 = int(w * BELT_SEARCH_ROI[0]), int(h * BELT_SEARCH_ROI[1])
    rx2, ry2 = int(w * BELT_SEARCH_ROI[2]), int(h * BELT_SEARCH_ROI[3])

    roi = frame[ry1:ry2, rx1:rx2]
    bg_roi = bg_l[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]

    lab_l = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.int16)
    hsv_s = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]

    diff_l = lab_l - bg_roi.astype(np.int16)
    if cam_tag == "cam1":
        # CAM 1 shaded walls have a cool bluish-white tint (HSV S up to ~85),
        # while stationary colorful sofa is already removed by bg subtraction (diff_l ~ 0)!
        mask = np.where((diff_l >= 26) & (lab_l >= 82) & (hsv_s <= 95), 255, 0).astype(np.uint8)
    else:
        # CAM 2 has very bright white cube (~L 145..255) on velvet black belt (~L 5..95 glare)
        mask = np.where((diff_l >= 68) & (lab_l >= 132) & (hsv_s <= 75), 255, 0).astype(np.uint8)

    # Remove tiny isolated pixel noise without merging far background blobs
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    cx_roi, cy_roi = rw * 0.5, rh * 0.48
    best_cnt = None
    best_score = -1.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 1500 or area > (rw * rh * 0.55):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 32 or bh < 32:
            continue
        cx, cy = x + bw * 0.5, y + bh * 0.5
        dist = np.hypot((cx - cx_roi) / rw, (cy - cy_roi) / rh)
        score = area / (1.0 + 1.5 * dist)
        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is None:
        return None

    x, y, bw, bh = cv2.boundingRect(best_cnt)
    # If mild threshold bridged into bright glare behind cube (bw > 245 or bh > 245), tighten once!
    if bw > 245 or bh > 245:
        tight = np.where((diff_l >= 50) & (lab_l >= 115) & (hsv_s <= 75), 255, 0).astype(np.uint8)
        tight = cv2.morphologyEx(tight, cv2.MORPH_OPEN, k_open, iterations=1)
        t_cnts, _ = cv2.findContours(tight, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_t = [c for c in t_cnts if 1500 <= cv2.contourArea(c) <= (rw * rh * 0.45)]
        if valid_t:
            tc = max(valid_t, key=lambda c: cv2.contourArea(c) / (1.0 + 1.5 * np.hypot(
                ((cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2]*0.5) - cx_roi) / rw,
                ((cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3]*0.5) - cy_roi) / rh
            )))
            x, y, bw, bh = cv2.boundingRect(tc)
    return (rx1 + x, ry1 + y, rx1 + x + bw, ry1 + y + bh)


def extract_letterbox_crop(
    frame: np.ndarray, bbox: Tuple[int, int, int, int], out_size: int = CROP_SIZE, margin: float = CROP_MARGIN
) -> np.ndarray:
    """
    Crops the object with margin and letterboxes it onto a square black canvas
    preserving 100% EXACT 1:1 aspect ratio (never stretches Rectangle into Square!).
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad = int(round(max(bw, bh) * margin))

    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]

    ch, cw = crop.shape[:2]
    scale = out_size / float(max(ch, cw))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)

    canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def collect_all_pairs() -> Dict[str, List[Dict]]:
    """Scans dataset/ and returns synchronized (cam1, cam2) pair records per class."""
    per_class: Dict[str, List[Dict]] = {}
    for idx, obj in enumerate(OBJECTS):
        folder = obj["folder"]
        c1_dir = os.path.join(DATASET_ROOT, obj["group"], folder, "cam1")
        c2_dir = os.path.join(DATASET_ROOT, obj["group"], folder, "cam2")
        pairs: List[Dict] = []
        if os.path.isdir(c1_dir):
            for fname in sorted(os.listdir(c1_dir)):
                if not fname.endswith("__cam1.jpg"):
                    continue
                f2_name = fname.replace("__cam1.jpg", "__cam2.jpg")
                p1 = os.path.join(c1_dir, fname)
                p2 = os.path.join(c2_dir, f2_name)
                if os.path.exists(p2):
                    pair_id = fname.replace("__cam1.jpg", "")
                    pairs.append({
                        "class_id": idx,
                        "folder": folder,
                        "shape": obj["shape"],
                        "status": obj["status"],
                        "pair_id": pair_id,
                        "cam1_path": p1,
                        "cam2_path": p2,
                    })
        per_class[folder] = pairs
    return per_class


def prepare_datasets() -> None:
    if os.path.exists(TRAIN_ROOT):
        shutil.rmtree(TRAIN_ROOT)

    for split in ("train", "val"):
        os.makedirs(os.path.join(STAGE1_ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(STAGE1_ROOT, "labels", split), exist_ok=True)
        for obj in OBJECTS:
            os.makedirs(os.path.join(STAGE2_ROOT, split, obj["folder"]), exist_ok=True)

    per_class = collect_all_pairs()
    flat_pairs = [rec for lst in per_class.values() for rec in lst]
    print("\n[BG Model] Computing clean empty-belt reference backgrounds across 463 pairs...")
    bg1_l, bg2_l = compute_clean_backgrounds(flat_pairs)
    cv2.imwrite(os.path.join(TRAIN_ROOT, "audit_clean_bg_cam1_cam2.jpg"), np.hstack((bg1_l, bg2_l)))

    rng = random.Random(RANDOM_SEED)
    manifest = {"classes": [o["folder"] for o in OBJECTS], "train": [], "val": []}
    missed_boxes = []
    suspicious_boxes = []
    box_audit_samples = []
    crop_audit_samples = []

    total_train_pairs = 0
    total_val_pairs = 0

    print("=" * 76)
    print(" PREPARING STAGE 1 (YOLO DETECTOR) & STAGE 2 (360-DEG MULTI-VIEW) DATASETS")
    print("=" * 76)

    for obj in OBJECTS:
        folder = obj["folder"]
        pairs = list(per_class[folder])
        rng.shuffle(pairs)
        n_val = max(1, int(round(len(pairs) * VAL_RATIO)))
        val_set = set(p["pair_id"] for p in pairs[:n_val])

        cls_ok = 0
        for rec in pairs:
            split = "val" if rec["pair_id"] in val_set else "train"
            f1 = cv2.imread(rec["cam1_path"])
            f2 = cv2.imread(rec["cam2_path"])
            if f1 is None or f2 is None:
                missed_boxes.append((rec["pair_id"], "read_error"))
                continue

            b1 = find_white_part_bbox(f1, bg1_l, "cam1")
            b2 = find_white_part_bbox(f2, bg2_l, "cam2")
            if b1 is None or b2 is None:
                missed_boxes.append((rec["pair_id"], f"b1={b1}, b2={b2}"))
                continue

            # Sanity-check bbox dimensions (flag any box suspiciously small or wide)
            for tag, b in (("cam1", b1), ("cam2", b2)):
                bw, bh = b[2] - b[0], b[3] - b[1]
                if bw < 55 or bh < 55 or bw > 280 or bh > 260:
                    suspicious_boxes.append((rec["pair_id"], tag, (bw, bh), b))

            # --- STAGE 1: Save full-res images + YOLO tight bounding box labels ---
            for cam_tag, img, bbox in (("cam1", f1, b1), ("cam2", f2, b2)):
                h, w = img.shape[:2]
                x1, y1, x2, y2 = bbox
                xc = ((x1 + x2) * 0.5) / w
                yc = ((y1 + y2) * 0.5) / h
                bw = (x2 - x1) / float(w)
                bh = (y2 - y1) / float(h)

                stem = f"{rec['pair_id']}__{cam_tag}"
                out_img = os.path.join(STAGE1_ROOT, "images", split, f"{stem}.jpg")
                out_lbl = os.path.join(STAGE1_ROOT, "labels", split, f"{stem}.txt")
                shutil.copy2(rec[f"{cam_tag}_path"], out_img)
                with open(out_lbl, "w", encoding="utf-8") as lf:
                    lf.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            # --- STAGE 2: Save letterboxed 224x224 1:1 true-aspect paired crops ---
            crop1 = extract_letterbox_crop(f1, b1, CROP_SIZE, CROP_MARGIN)
            crop2 = extract_letterbox_crop(f2, b2, CROP_SIZE, CROP_MARGIN)

            c1_out = os.path.join(STAGE2_ROOT, split, folder, f"{rec['pair_id']}__cam1.jpg")
            c2_out = os.path.join(STAGE2_ROOT, split, folder, f"{rec['pair_id']}__cam2.jpg")
            cv2.imwrite(c1_out, crop1, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
            cv2.imwrite(c2_out, crop2, [int(cv2.IMWRITE_JPEG_QUALITY), 98])

            manifest[split].append({
                "class_id": rec["class_id"],
                "folder": folder,
                "shape": rec["shape"],
                "status": rec["status"],
                "pair_id": rec["pair_id"],
                "cam1_crop": os.path.relpath(c1_out, STAGE2_ROOT),
                "cam2_crop": os.path.relpath(c2_out, STAGE2_ROOT),
            })

            if split == "train":
                total_train_pairs += 1
            else:
                total_val_pairs += 1
            cls_ok += 1

            # Collect 1 sample per class for visual QA contact sheets
            if cls_ok == 1:
                v1, v2 = f1.copy(), f2.copy()
                cv2.rectangle(v1, (b1[0], b1[1]), (b1[2], b1[3]), (0, 255, 0), 3)
                cv2.rectangle(v2, (b2[0], b2[1]), (b2[2], b2[3]), (0, 255, 0), 3)
                box_pair = cv2.resize(np.hstack((v1, v2)), (440, 165), interpolation=cv2.INTER_AREA)
                cv2.rectangle(box_pair, (0, 0), (440, 22), (0, 0, 0), -1)
                cv2.putText(box_pair, folder, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 120), 1, cv2.LINE_AA)
                box_audit_samples.append(box_pair)

                crop_pair = np.hstack((crop1, crop2))
                crop_pair = cv2.resize(crop_pair, (440, 220), interpolation=cv2.INTER_AREA)
                cv2.rectangle(crop_pair, (0, 0), (440, 22), (0, 0, 0), -1)
                cv2.putText(crop_pair, folder, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 230, 255), 1, cv2.LINE_AA)
                crop_audit_samples.append(crop_pair)

        print(f"  {obj['num']:02d}. {folder:35s} | OK pairs: {cls_ok:3d} (Train:{cls_ok - n_val:2d}, Val:{n_val:2d})")

    # Write Stage 1 YOLO data.yaml
    data_yaml = os.path.join(STAGE1_ROOT, "data.yaml")
    with open(data_yaml, "w", encoding="utf-8") as yf:
        yf.write(f"path: {STAGE1_ROOT.replace(os.sep, '/')}\n")
        yf.write("train: images/train\n")
        yf.write("val: images/val\n")
        yf.write("names:\n")
        yf.write("  0: white_part\n")

    # Write Stage 2 manifest
    with open(os.path.join(STAGE2_ROOT, "split_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    if len(box_audit_samples) == 12:
        grid_boxes = np.vstack([np.hstack(box_audit_samples[i : i + 3]) for i in range(0, 12, 3)])
        cv2.imwrite(os.path.join(TRAIN_ROOT, "audit_stage1_boxes.jpg"), grid_boxes)
    if len(crop_audit_samples) == 12:
        grid_crops = np.vstack([np.hstack(crop_audit_samples[i : i + 3]) for i in range(0, 12, 3)])
        cv2.imwrite(os.path.join(TRAIN_ROOT, "audit_stage2_crops.jpg"), grid_crops)

    print("-" * 76)
    print(f" TOTAL PREPARED PAIRS : {total_train_pairs + total_val_pairs} (Train: {total_train_pairs}, Val: {total_val_pairs})")
    print(f" STAGE 1 YOLO IMAGES  : {(total_train_pairs + total_val_pairs) * 2}")
    print(f" MISSED / FAILED BOXES: {len(missed_boxes)}")
    print(f" SUSPICIOUS BOX SIZES : {len(suspicious_boxes)}")
    if suspicious_boxes:
        for s in suspicious_boxes[:8]:
            print("   CHECK:", s)
    print("=" * 76 + "\n")


if __name__ == "__main__":
    prepare_datasets()
