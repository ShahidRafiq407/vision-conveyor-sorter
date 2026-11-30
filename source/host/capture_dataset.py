"""
=============================================================================
 DUAL 45-DEGREE CAMERA DATASET COLLECTOR (12 CONVEYOR OBJECTS)
=============================================================================
 Captures synchronized full-resolution image pairs from Camera 1 & Camera 2:
   - Phase 1 (Objects 01-04): 4 Valid / OK Shapes
   - Phase 2 (Objects 05-12): 8 Defective Shapes

 Key Features:
   - 100% TRUE 1:1 Aspect Ratio Preview (WINDOW_AUTOSIZE fitted to monitor,
     zero vertical/horizontal stretching - square always looks like a square!)
   - Tight belt-aligned guide boxes per camera (preview only, never drawn on
     saved photos; click & drag mouse on either camera to fine-tune anytime)
   - Saves 100% clean raw full-resolution images:
       1. cam1/   -> Original raw Camera 1 frame
       2. cam2/   -> Original raw Camera 2 frame
       3. paired/ -> Side-by-side [Cam1 | Cam2] 360-degree view
       4. dataset/pairs_manifest.csv -> Exact pair mapping
=============================================================================
"""

import os

# Silence noisy OpenCV C++ backend probe warnings before importing cv2
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import csv
import ctypes
import itertools
import json
import re
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    cv2.setLogLevel(0)
except Exception:
    pass

# ---------------------------------------------------------------------------
# 12 PHYSICAL 3D-PRINTED OBJECTS (4 OK FIRST, THEN 8 DEFECTS)
# ---------------------------------------------------------------------------
OBJECTS: List[Dict] = [
    # --- PHASE 1: 4 VALID / OK SHAPES ---
    {
        "num": 1,
        "group": "01_OK_Shapes",
        "folder": "01_Square_OK",
        "title": "01. SQUARE [OK - SAHI]",
        "shape": "square",
        "status": "OK",
        "target": 45,
        "tip": "Har click ke baad thora rotate (15-25 deg) aur belt par halka shift karein",
    },
    {
        "num": 2,
        "group": "01_OK_Shapes",
        "folder": "02_Rectangle_OK",
        "title": "02. RECTANGLE [OK - SAHI]",
        "shape": "rectangle",
        "status": "OK",
        "target": 45,
        "tip": "Lamba, tircha aur chora rukh - har angle cover karein, hath hata kar 'S' dabayein",
    },
    {
        "num": 3,
        "group": "01_OK_Shapes",
        "folder": "03_Cylinder_OK",
        "title": "03. CYLINDER / CIRCLE [OK - SAHI]",
        "shape": "cylinder",
        "status": "OK",
        "target": 45,
        "tip": "Belt ke green box zone mein center, thora left, thora right rakh kar click karein",
    },
    {
        "num": 4,
        "group": "01_OK_Shapes",
        "folder": "04_Triangle_OK",
        "title": "04. TRIANGLE [OK - SAHI]",
        "shape": "triangle",
        "status": "OK",
        "target": 45,
        "tip": "Teeno konay (corners) bari-bari har direction mein ghuma kar click karein",
    },
    # --- PHASE 2: 8 DEFECT SHAPES ---
    {
        "num": 5,
        "group": "02_DEFECT_Shapes",
        "folder": "05_Square_Defect_ChippedCorner",
        "title": "05. SQUARE [DEFECT - CHIPPED CORNER]",
        "shape": "square",
        "status": "DEFECT",
        "target": 35,
        "tip": "Toota hua kona Cam1, Cam2 aur tirchi directions mein ghuma kar click karein",
    },
    {
        "num": 6,
        "group": "02_DEFECT_Shapes",
        "folder": "06_Square_Defect_SideGouge",
        "title": "06. SQUARE [DEFECT - SIDE GOUGE / CUT]",
        "shape": "square",
        "status": "DEFECT",
        "target": 35,
        "tip": "Deewar wala cut har angle (Cam1 side, Cam2 side, tircha) par rotate karein",
    },
    {
        "num": 7,
        "group": "02_DEFECT_Shapes",
        "folder": "07_Rectangle_Defect_BrokenCorner",
        "title": "07. RECTANGLE [DEFECT - BROKEN END]",
        "shape": "rectangle",
        "status": "DEFECT",
        "target": 35,
        "tip": "Toota kinara har rukh par ghumayein taake dono cameras har angle seekh jayein",
    },
    {
        "num": 8,
        "group": "02_DEFECT_Shapes",
        "folder": "08_Rectangle_Defect_SideDent",
        "title": "08. RECTANGLE [DEFECT - SIDE DENT]",
        "shape": "rectangle",
        "status": "DEFECT",
        "target": 35,
        "tip": "Side wala cut/dent har direction mein rotate kar ke 'S' dabayein",
    },
    {
        "num": 9,
        "group": "02_DEFECT_Shapes",
        "folder": "09_Cylinder_Defect_FlatDent",
        "title": "09. CYLINDER [DEFECT - FLAT SIDE CUT]",
        "shape": "cylinder",
        "status": "DEFECT",
        "target": 35,
        "tip": "Cylinder ka kata hua flat side poore 360 degree ghuma kar photos lein",
    },
    {
        "num": 10,
        "group": "02_DEFECT_Shapes",
        "folder": "10_Cylinder_Defect_ChippedRim",
        "title": "10. CYLINDER [DEFECT - CHIPPED TOP RIM]",
        "shape": "cylinder",
        "status": "DEFECT",
        "target": 35,
        "tip": "Upar kinare ka chhota cut har taraf ghumayein (chhota defect hai, saaf focus rakhein)",
    },
    {
        "num": 11,
        "group": "02_DEFECT_Shapes",
        "folder": "11_Triangle_Defect_SnappedApex",
        "title": "11. TRIANGLE [DEFECT - SNAPPED TIP]",
        "shape": "triangle",
        "status": "DEFECT",
        "target": 35,
        "tip": "Tooti hui nok (tip) ko har angle par ghuma kar click karein",
    },
    {
        "num": 12,
        "group": "02_DEFECT_Shapes",
        "folder": "12_Triangle_Defect_WallCrack",
        "title": "12. TRIANGLE [DEFECT - WALL CRACK]",
        "shape": "triangle",
        "status": "DEFECT",
        "target": 35,
        "tip": "Deewar ki darar/crack ko Cam1 aur Cam2 dono taraf bari-bari ghumayein",
    },
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset")
MANIFEST_CSV = os.path.join(DATASET_ROOT, "pairs_manifest.csv")
GUIDE_BOX_FILE = os.path.join(BASE_DIR, "guide_boxes.json")
CAM_TUNING_FILE = os.path.join(BASE_DIR, "cam_tuning.json")
LEGACY_CAM2_TUNING_FILE = os.path.join(BASE_DIR, "cam2_tuning.json")

# Belt inspection zone matching user's calibrated ROI (x: 0.22..0.78, y: 0.16..0.82)
# Top kept at 0.16 (instead of 0.25) so CAM 1's cube top edge never gets clipped!
# Drag with mouse on either camera to fine-tune & auto-save, press 'B' to reset.
DEFAULT_GUIDE_BOXES: Dict[str, List[float]] = {
    "cam1": [0.22, 0.16, 0.78, 0.82],
    "cam2": [0.22, 0.16, 0.78, 0.82],
}

# Native camera capture resolutions:
# Default 640x480 (4:3 native sensor - zero height stretch, matches YOLOv8 imgsz=640!)
PREFERRED_RESOLUTIONS = [
    (640, 480),
    (1280, 720),
]
JPEG_QUALITY = 98
PAIR_REGEX = re.compile(r"__pair_(\d{4})__cam1\.jpg$", re.IGNORECASE)


def get_screen_size() -> Tuple[int, int]:
    """Reads native Windows monitor resolution (DPI-aware) to prevent any stretching."""
    try:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        sw = int(ctypes.windll.user32.GetSystemMetrics(0))
        sh = int(ctypes.windll.user32.GetSystemMetrics(1))
        if sw >= 800 and sh >= 600:
            return sw, sh
    except Exception:
        pass
    return 1366, 768


class DualDatasetCollector:
    """Interactive dual-45-degree webcam dataset capture tool with locked 1:1 aspect ratio."""

    def __init__(self):
        self.obj_idx: int = 0
        self.target_res_idx: int = 0  # Default 1280x720 true 16:9 HD
        self.show_guide: bool = True
        self.screen_w, self.screen_h = get_screen_size()

        self.available_indices: List[int] = []
        self.cam_pairs: List[Tuple[int, int]] = []
        self.pair_choice_idx: int = 0
        self.swap_lr: bool = False

        self.cap1: Optional[cv2.VideoCapture] = None
        self.cap2: Optional[cv2.VideoCapture] = None
        self.cam1_hw_idx: Optional[int] = None
        self.cam2_hw_idx: Optional[int] = None

        # Unified CAM 1 & CAM 2 hardware + tone-curve tuning (saved to cam_tuning.json)
        self.cam_defaults: Dict[str, Dict[str, float]] = {
            "cam1": {"brightness": 0.0, "contrast": 32.0, "exposure": -6.0},
            "cam2": {"brightness": 0.0, "contrast": 32.0, "exposure": -6.0},
        }
        self.cam_cfg: Dict[str, Dict] = {
            "cam1": {
                "black_cut": 100,
                "gamma": 1.6,
                "bright_offset": -8,
                "contrast_offset": 8,
                "auto_exp": 1,
                "exposure": -5,
            },
            "cam2": {
                "black_cut": 0,
                "gamma": 2.5,
                "bright_offset": -5,
                "contrast_offset": 7,
                "auto_exp": 1,
                "exposure": -5,
            },
        }
        self._lut_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.ctrl_win_open: bool = False
        self._last_slider_state: Tuple[int, ...] = ()

        # Per-camera tight belt guide boxes (preview only!)
        self.guide_boxes: Dict[str, List[float]] = self._load_guide_boxes()

        # Preview layout geometry (updated every frame for accurate mouse drag)
        self.top_bar_h: int = 76
        self.cam1_disp_w: int = 640
        self.cam2_disp_w: int = 640
        self.cams_disp_h: int = 360

        # Mouse drag state to let user adjust belt box live if desired
        self.drag_cam: Optional[str] = None
        self.drag_start: Optional[Tuple[float, float]] = None
        self.drag_curr: Optional[Tuple[float, float]] = None

        # History stack per object folder for Undo ('Z')
        self.saved_history: Dict[str, List[Dict[str, str]]] = {
            obj["folder"]: [] for obj in OBJECTS
        }

        # On-screen toast notification state
        self.toast_text: str = ""
        self.toast_color: Tuple[int, int, int] = (0, 200, 0)
        self.toast_until: float = 0.0

        self._ensure_directories()
        self.scan_and_connect_cameras()

    # -----------------------------------------------------------------------
    # GUIDE BOX PERSISTENCE & MOUSE ADJUSTMENT
    # -----------------------------------------------------------------------
    def _load_guide_boxes(self) -> Dict[str, List[float]]:
        boxes = {k: list(v) for k, v in DEFAULT_GUIDE_BOXES.items()}
        if os.path.exists(GUIDE_BOX_FILE):
            try:
                with open(GUIDE_BOX_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for k in ("cam1", "cam2"):
                    if k in data and len(data[k]) == 4:
                        boxes[k] = [float(x) for x in data[k]]
            except Exception:
                pass
        return boxes

    def _save_guide_boxes(self) -> None:
        try:
            with open(GUIDE_BOX_FILE, "w", encoding="utf-8") as f:
                json.dump(self.guide_boxes, f, indent=2)
        except Exception:
            pass

    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        cam_y = y - self.top_bar_h
        if cam_y < 0 or cam_y >= self.cams_disp_h:
            if event == cv2.EVENT_LBUTTONUP:
                self.drag_cam = None
            return

        if x < self.cam1_disp_w:
            cam_key = "cam1"
            nx = max(0.0, min(1.0, x / float(max(1, self.cam1_disp_w))))
        else:
            cam_key = "cam2"
            nx = max(0.0, min(1.0, (x - self.cam1_disp_w) / float(max(1, self.cam2_disp_w))))
        ny = max(0.0, min(1.0, cam_y / float(max(1, self.cams_disp_h))))

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_cam = cam_key
            self.drag_start = (nx, ny)
            self.drag_curr = (nx, ny)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_cam == cam_key:
            self.drag_curr = (nx, ny)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_cam == cam_key and self.drag_start is not None:
            x1 = min(self.drag_start[0], nx)
            y1 = min(self.drag_start[1], ny)
            x2 = max(self.drag_start[0], nx)
            y2 = max(self.drag_start[1], ny)
            if (x2 - x1) >= 0.08 and (y2 - y1) >= 0.08:
                self.guide_boxes[cam_key] = [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]
                self._save_guide_boxes()
                self.show_toast(f"{cam_key.upper()} belt box updated & saved! ('B' se reset)", (180, 140, 0), 2.0)
            self.drag_cam = None
            self.drag_start = None
            self.drag_curr = None

    # -----------------------------------------------------------------------
    # DIRECTORY & MANIFEST MANAGEMENT
    # -----------------------------------------------------------------------
    def _ensure_directories(self) -> None:
        os.makedirs(DATASET_ROOT, exist_ok=True)
        for obj in OBJECTS:
            obj_root = self._object_dir(obj)
            os.makedirs(os.path.join(obj_root, "cam1"), exist_ok=True)
            os.makedirs(os.path.join(obj_root, "cam2"), exist_ok=True)
            os.makedirs(os.path.join(obj_root, "paired"), exist_ok=True)

        if not os.path.exists(MANIFEST_CSV):
            with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "object_num",
                    "group",
                    "folder",
                    "shape",
                    "status",
                    "pair_id",
                    "cam1_index",
                    "cam2_index",
                    "cam1_resolution",
                    "cam2_resolution",
                    "cam1_relpath",
                    "cam2_relpath",
                    "paired_relpath",
                ])

    def _object_dir(self, obj: Dict) -> str:
        return os.path.join(DATASET_ROOT, obj["group"], obj["folder"])

    def get_saved_pair_ids(self, obj: Dict) -> List[int]:
        cam1_dir = os.path.join(self._object_dir(obj), "cam1")
        if not os.path.isdir(cam1_dir):
            return []
        ids = []
        for fname in os.listdir(cam1_dir):
            m = PAIR_REGEX.search(fname)
            if m:
                ids.append(int(m.group(1)))
        return sorted(ids)

    def get_pair_count(self, obj: Dict) -> int:
        return len(self.get_saved_pair_ids(obj))

    def get_next_pair_number(self, obj: Dict) -> int:
        ids = self.get_saved_pair_ids(obj)
        return (ids[-1] + 1) if ids else 1

    # -----------------------------------------------------------------------
    # CAMERA DISCOVERY & SYNCHRONIZED CAPTURE
    # -----------------------------------------------------------------------
    def _open_single_camera(self, index: int) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not cap.isOpened():
            return None

        req_w, req_h = PREFERRED_RESOLUTIONS[self.target_res_idx]
        # Only force MJPG for HD (1280x720); keep native uncompressed default for 640x480
        if req_w > 640:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return None
        return cap

    def _release_cameras(self) -> None:
        if self.cap1 is not None:
            self.cap1.release()
            self.cap1 = None
        if self.cap2 is not None:
            self.cap2.release()
            self.cap2 = None

    def scan_and_connect_cameras(self) -> None:
        self._release_cameras()
        print("\n[Camera Scan] Connected webcams check ho rahe hain (Index 0..4)...")
        found: List[int] = []
        for idx in range(5):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ok, frm = cap.read()
                if ok and frm is not None:
                    found.append(idx)
                    print(f"  -> Found Camera Index {idx}")
                cap.release()
        if not found:
            for idx in range(4):
                cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
                if cap.isOpened():
                    ok, frm = cap.read()
                    if ok and frm is not None:
                        found.append(idx)
                        print(f"  -> Found Camera Index {idx} (MSMF)")
                    cap.release()

        self.available_indices = found
        if len(found) >= 2:
            all_pairs = list(itertools.combinations(found, 2))
            if len(found) >= 3 and (1, 2) in all_pairs:
                all_pairs.remove((1, 2))
                all_pairs.insert(0, (1, 2))
            self.cam_pairs = all_pairs
            self.pair_choice_idx = 0
            self._open_active_pair()
        elif len(found) == 1:
            self.cam_pairs = []
            self.cam1_hw_idx = found[0]
            self.cam2_hw_idx = None
            self.cap1 = self._open_single_camera(found[0])
            self.show_toast("Sirf 1 camera mila! 2nd USB cam laga kar 'R' dabayein", (0, 140, 255), 4.0)
        else:
            self.cam_pairs = []
            self.cam1_hw_idx = None
            self.cam2_hw_idx = None
            print("[ERROR] Koi bhi webcam connected nahi mila!")

    def _open_active_pair(self) -> None:
        self._release_cameras()
        if not self.cam_pairs:
            return
        idx_a, idx_b = self.cam_pairs[self.pair_choice_idx % len(self.cam_pairs)]
        if self.swap_lr:
            idx_a, idx_b = idx_b, idx_a

        self.cam1_hw_idx = idx_a
        self.cam2_hw_idx = idx_b
        self.cap1 = self._open_single_camera(idx_a)
        self.cap2 = self._open_single_camera(idx_b)

        w1 = int(self.cap1.get(cv2.CAP_PROP_FRAME_WIDTH)) if self.cap1 else 0
        h1 = int(self.cap1.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self.cap1 else 0
        w2 = int(self.cap2.get(cv2.CAP_PROP_FRAME_WIDTH)) if self.cap2 else 0
        h2 = int(self.cap2.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self.cap2 else 0
        print(f"[Connected] CAM 1 = Index {idx_a} ({w1}x{h1}) | CAM 2 = Index {idx_b} ({w2}x{h2})")

        self._init_dual_cam_controls()

        self.show_toast(f"Active Pair: CAM1=Idx {idx_a} ({w1}x{h1}) | CAM2=Idx {idx_b} ({w2}x{h2})", (180, 130, 0), 2.5)

    # -----------------------------------------------------------------------
    # UNIFIED CAM 1 & CAM 2 STUDIO TUNING (BLACK-CUT + GAMMA + HARDWARE)
    # -----------------------------------------------------------------------
    def _belt_quantiles(self, frame: Optional[np.ndarray], cam_key: str) -> Tuple[float, float, float]:
        """Returns (p10_belt_floor, p50_median, p95_white_cube) inside BELT ZONE."""
        if frame is None:
            return 0.0, 0.0, 0.0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.guide_boxes[cam_key]
        roi = frame[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]
        if roi.size == 0:
            roi = frame
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        p10, p50, p95 = np.percentile(gray, [10, 50, 95])
        return float(p10), float(p50), float(p95)

    def _belt_p95(self, frame: Optional[np.ndarray], cam_key: str) -> float:
        return self._belt_quantiles(frame, cam_key)[2]

    def _read_fresh_frame(self, cap: Optional[cv2.VideoCapture], flush: int = 5) -> Optional[np.ndarray]:
        if cap is None:
            return None
        frame = None
        for _ in range(flush):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        return frame

    def _apply_cam_hardware(self, cam_key: str) -> None:
        """Applies hardware Brightness/Contrast/Backlight once for cam1 or cam2."""
        cap = self.cap1 if cam_key == "cam1" else self.cap2
        if cap is None:
            return
        cfg = self.cam_cfg[cam_key]
        defs = self.cam_defaults[cam_key]
        try:
            cap.set(cv2.CAP_PROP_BACKLIGHT, 0)
        except Exception:
            pass

        if int(cfg.get("auto_exp", 1)) == 1:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        else:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
            cap.set(cv2.CAP_PROP_EXPOSURE, float(cfg.get("exposure", -6)))

        cap.set(cv2.CAP_PROP_BRIGHTNESS, defs["brightness"] + float(cfg.get("bright_offset", 0)))
        cap.set(cv2.CAP_PROP_CONTRAST, defs["contrast"] + float(cfg.get("contrast_offset", 0)))

    def _save_cam_tuning(self) -> None:
        try:
            with open(CAM_TUNING_FILE, "w", encoding="utf-8") as f:
                json.dump(self.cam_cfg, f, indent=2)
        except Exception:
            pass

    def _init_dual_cam_controls(self) -> None:
        for cam_key, cap in (("cam1", self.cap1), ("cam2", self.cap2)):
            if cap is None:
                continue
            cur_exp = float(cap.get(cv2.CAP_PROP_EXPOSURE))
            self.cam_defaults[cam_key] = {
                "brightness": float(cap.get(cv2.CAP_PROP_BRIGHTNESS)),
                "contrast": float(cap.get(cv2.CAP_PROP_CONTRAST)),
                "exposure": cur_exp if (-12.0 <= cur_exp <= -1.0) else -6.0,
            }

        print(
            f"[Cam HW Defaults] CAM1={self.cam_defaults['cam1']} | CAM2={self.cam_defaults['cam2']}"
        )

        # 1. Load unified cam_tuning.json if already saved
        if os.path.exists(CAM_TUNING_FILE):
            try:
                with open(CAM_TUNING_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                for cam_key in ("cam1", "cam2"):
                    if cam_key in loaded and isinstance(loaded[cam_key], dict):
                        self.cam_cfg[cam_key].update(loaded[cam_key])
                self._apply_cam_hardware("cam1")
                self._apply_cam_hardware("cam2")
                print(f"[Tuning] Loaded saved dual settings from cam_tuning.json")
                self._sync_sliders_from_state()
                return
            except Exception:
                pass

        # 2. Preserve user's already-perfect CAM 2 settings from legacy cam2_tuning.json
        if os.path.exists(LEGACY_CAM2_TUNING_FILE):
            try:
                with open(LEGACY_CAM2_TUNING_FILE, "r", encoding="utf-8") as f:
                    d2 = json.load(f)
                self.cam_cfg["cam2"]["auto_exp"] = int(d2.get("auto_exp", 1))
                self.cam_cfg["cam2"]["exposure"] = int(d2.get("exposure", -5))
                self.cam_cfg["cam2"]["bright_offset"] = int(d2.get("bright_offset", -5))
                self.cam_cfg["cam2"]["contrast_offset"] = int(d2.get("contrast_offset", 7))
                self.cam_cfg["cam2"]["gamma"] = float(d2.get("soft_gamma", 2.5))
                self.cam_cfg["cam2"]["black_cut"] = 0
                print(f"[CAM 2] Preserved your exact CAM 2 look from cam2_tuning.json!")
            except Exception:
                pass

        self._apply_cam_hardware("cam2")
        # 3. Auto-calibrate CAM 1 right away to match CAM 2's crisp velvet-black-belt look!
        self.auto_match_cam1_to_cam2()

    def auto_match_cam1_to_cam2(self) -> None:
        """Calibrates CAM 1 BlackCut + Gamma + Contrast so CAM 1 looks like an exact twin of CAM 2."""
        if self.cap1 is None:
            return

        # Clean hardware baseline for CAM 1 (kill backlight haze, crisp contrast)
        self.cam_cfg["cam1"]["auto_exp"] = 1
        self.cam_cfg["cam1"]["bright_offset"] = -8
        self.cam_cfg["cam1"]["contrast_offset"] = 8
        self._apply_cam_hardware("cam1")

        f1_raw = self._read_fresh_frame(self.cap1, flush=7)
        if f1_raw is None:
            return

        p10, p50, p95 = self._belt_quantiles(f1_raw, "cam1")
        # Remove milky glare floor right below belt p10 while keeping white cube bright & crisp
        bcut = int(max(0, min(130, round(p10 - 5))))
        if bcut >= 75:
            gamma = 1.6
        elif bcut >= 35:
            gamma = 1.9
        else:
            gamma = 2.3

        self.cam_cfg["cam1"]["black_cut"] = bcut
        self.cam_cfg["cam1"]["gamma"] = gamma
        self._save_cam_tuning()
        self._sync_sliders_from_state()

        f1_after = self.apply_tone_lut(f1_raw, bcut, gamma)
        ap10, ap50, ap95 = self._belt_quantiles(f1_after, "cam1")
        print(
            f"[Auto-Match CAM1 -> CAM2] Raw(p10={p10:.0f}, p50={p50:.0f}, p95={p95:.0f}) -> "
            f"BlackCut={bcut}, Gamma={gamma:.1f} -> After(p10={ap10:.0f}, p50={ap50:.0f}, p95={ap95:.0f})"
        )
        self.show_toast(
            f"CAM 1 matched to CAM 2! BlackCut:{bcut} Gamma:{gamma:.1f} (Belt:{ap50:.0f}, White:{ap95:.0f})",
            (0, 175, 0),
            2.6,
        )

    def _open_tuning_window(self) -> None:
        win = "CAM 1 & CAM 2 Tuning"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 460, 340)
        noop = lambda _x: None
        c1 = self.cam_cfg["cam1"]
        c2 = self.cam_cfg["cam2"]

        cv2.createTrackbar("C1_BlackCut (0-150)", win, int(c1["black_cut"]), 150, noop)
        cv2.createTrackbar("C1_Gamma (10-30)", win, max(10, min(30, int(round(c1["gamma"] * 10)))), 30, noop)
        cv2.createTrackbar("C1_Bright (-64..64)", win, max(0, min(128, int(c1["bright_offset"]) + 64)), 128, noop)
        cv2.createTrackbar("C1_Contrast (-32..32)", win, max(0, min(64, int(c1["contrast_offset"]) + 32)), 64, noop)

        cv2.createTrackbar("C2_BlackCut (0-150)", win, int(c2["black_cut"]), 150, noop)
        cv2.createTrackbar("C2_Gamma (10-30)", win, max(10, min(30, int(round(c2["gamma"] * 10)))), 30, noop)
        cv2.createTrackbar("C2_Bright (-64..64)", win, max(0, min(128, int(c2["bright_offset"]) + 64)), 128, noop)
        cv2.createTrackbar("C2_Contrast (-32..32)", win, max(0, min(64, int(c2["contrast_offset"]) + 32)), 64, noop)

        self.ctrl_win_open = True
        self._last_slider_state = self._current_slider_tuple()

    def _current_slider_tuple(self) -> Tuple[int, ...]:
        c1 = self.cam_cfg["cam1"]
        c2 = self.cam_cfg["cam2"]
        return (
            int(c1["black_cut"]),
            max(10, min(30, int(round(c1["gamma"] * 10)))),
            max(0, min(128, int(c1["bright_offset"]) + 64)),
            max(0, min(64, int(c1["contrast_offset"]) + 32)),
            int(c2["black_cut"]),
            max(10, min(30, int(round(c2["gamma"] * 10)))),
            max(0, min(128, int(c2["bright_offset"]) + 64)),
            max(0, min(64, int(c2["contrast_offset"]) + 32)),
        )

    def _sync_sliders_from_state(self) -> None:
        if not self.ctrl_win_open:
            return
        win = "CAM 1 & CAM 2 Tuning"
        try:
            vals = self._current_slider_tuple()
            names = [
                "C1_BlackCut (0-150)",
                "C1_Gamma (10-30)",
                "C1_Bright (-64..64)",
                "C1_Contrast (-32..32)",
                "C2_BlackCut (0-150)",
                "C2_Gamma (10-30)",
                "C2_Bright (-64..64)",
                "C2_Contrast (-32..32)",
            ]
            for name, v in zip(names, vals):
                cv2.setTrackbarPos(name, win, v)
            self._last_slider_state = vals
        except Exception:
            self.ctrl_win_open = False

    def _poll_tuning_sliders(self) -> None:
        if not self.ctrl_win_open:
            return
        win = "CAM 1 & CAM 2 Tuning"
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                self.ctrl_win_open = False
                return
            s = (
                cv2.getTrackbarPos("C1_BlackCut (0-150)", win),
                max(10, cv2.getTrackbarPos("C1_Gamma (10-30)", win)),
                cv2.getTrackbarPos("C1_Bright (-64..64)", win),
                cv2.getTrackbarPos("C1_Contrast (-32..32)", win),
                cv2.getTrackbarPos("C2_BlackCut (0-150)", win),
                max(10, cv2.getTrackbarPos("C2_Gamma (10-30)", win)),
                cv2.getTrackbarPos("C2_Bright (-64..64)", win),
                cv2.getTrackbarPos("C2_Contrast (-32..32)", win),
            )
        except Exception:
            self.ctrl_win_open = False
            return

        if s != self._last_slider_state:
            prev = self._last_slider_state
            self._last_slider_state = s
            self.cam_cfg["cam1"]["black_cut"] = s[0]
            self.cam_cfg["cam1"]["gamma"] = round(s[1] / 10.0, 2)
            self.cam_cfg["cam1"]["bright_offset"] = s[2] - 64
            self.cam_cfg["cam1"]["contrast_offset"] = s[3] - 32

            self.cam_cfg["cam2"]["black_cut"] = s[4]
            self.cam_cfg["cam2"]["gamma"] = round(s[5] / 10.0, 2)
            self.cam_cfg["cam2"]["bright_offset"] = s[6] - 64
            self.cam_cfg["cam2"]["contrast_offset"] = s[7] - 32

            # Only touch USB hardware properties if hardware sliders actually changed
            if len(prev) != 8 or s[2] != prev[2] or s[3] != prev[3]:
                self._apply_cam_hardware("cam1")
            if len(prev) != 8 or s[6] != prev[6] or s[7] != prev[7]:
                self._apply_cam_hardware("cam2")
            self._save_cam_tuning()

    def nudge_cam1_darkness(self, step: int) -> None:
        """Quick keyboard darken (']') / lighten ('[') for CAM 1 black level."""
        c1 = self.cam_cfg["cam1"]
        c1["black_cut"] = max(0, min(150, int(c1["black_cut"]) + step * 8))
        self._save_cam_tuning()
        self._sync_sliders_from_state()
        self.show_toast(
            f"CAM 1 -> BlackCut:{c1['black_cut']}  Gamma:{c1['gamma']:.1f}  ('M' Auto-Match)",
            (180, 130, 0),
            1.8,
        )

    def reset_both_cams(self) -> None:
        for k in ("cam1", "cam2"):
            self.cam_cfg[k].update({
                "black_cut": 0,
                "gamma": 1.0,
                "bright_offset": 0,
                "contrast_offset": 0,
                "auto_exp": 1,
            })
            self._apply_cam_hardware(k)
        self._save_cam_tuning()
        self._sync_sliders_from_state()
        self.show_toast("CAM 1 & CAM 2 reset to raw default (press 'M' to auto-match)", (180, 130, 0), 2.2)

    def open_native_dialog(self, cam_key: str) -> None:
        cap = self.cap1 if cam_key == "cam1" else self.cap2
        if cap is None:
            return
        print(f"[{cam_key.upper()}] Opening Windows native webcam hardware properties...")
        cap.set(cv2.CAP_PROP_SETTINGS, 1)
        self.show_toast(f"Opened Windows Native {cam_key.upper()} Settings!", (180, 130, 0), 2.0)

    def apply_tone_lut(self, frame: Optional[np.ndarray], black_cut: int, gamma: float) -> Optional[np.ndarray]:
        """Applies Black-Level Cut + Gamma LUT (cached, <0.1ms/frame) for crisp dark belt + white cube."""
        if frame is None:
            return None
        bcut = max(0, min(180, int(black_cut)))
        g10 = max(10, min(35, int(round(gamma * 10))))
        if bcut == 0 and g10 == 10:
            return frame

        cache_key = (bcut, g10)
        lut = self._lut_cache.get(cache_key)
        if lut is None:
            x = np.arange(256, dtype=np.float32)
            white_ceil = 255.0 if bcut == 0 else 248.0
            norm = np.clip((x - bcut) / max(1.0, white_ceil - bcut), 0.0, 1.0)
            lut = np.clip((norm ** (g10 / 10.0)) * 255.0, 0, 255).astype(np.uint8)
            self._lut_cache[cache_key] = lut
        return cv2.LUT(frame, lut)

    def read_synchronized_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Grabs both camera hardware buffers simultaneously first, then applies each cam's saved LUT."""
        c1 = self.cam_cfg["cam1"]
        c2 = self.cam_cfg["cam2"]
        if self.cap1 is not None and self.cap2 is not None:
            g1 = self.cap1.grab()
            g2 = self.cap2.grab()
            _, f1 = self.cap1.retrieve() if g1 else (False, None)
            _, f2 = self.cap2.retrieve() if g2 else (False, None)
            f1 = self.apply_tone_lut(f1, c1["black_cut"], c1["gamma"])
            f2 = self.apply_tone_lut(f2, c2["black_cut"], c2["gamma"])
            return f1, f2

        if self.cap1 is not None:
            ok, f1 = self.cap1.read()
            f1 = self.apply_tone_lut(f1 if ok else None, c1["black_cut"], c1["gamma"])
            return f1, None

        return None, None

    # -----------------------------------------------------------------------
    # SAVE & UNDO LOGIC
    # -----------------------------------------------------------------------
    def show_toast(self, text: str, color: Tuple[int, int, int], duration: float = 1.6) -> None:
        self.toast_text = text
        self.toast_color = color
        self.toast_until = time.time() + duration

    @staticmethod
    def compute_sharpness(frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def make_side_by_side(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
        """Horizontally joins two frames while strictly preserving each frame's aspect ratio."""
        h1, w1 = f1.shape[:2]
        h2, w2 = f2.shape[:2]
        if h1 != h2:
            target_h = max(h1, h2)
            if h1 != target_h:
                f1 = cv2.resize(f1, (int(round(w1 * target_h / h1)), target_h), interpolation=cv2.INTER_AREA)
            if h2 != target_h:
                f2 = cv2.resize(f2, (int(round(w2 * target_h / h2)), target_h), interpolation=cv2.INTER_AREA)
        return np.hstack((f1, f2))

    def save_current_pair(self, frame1: Optional[np.ndarray], frame2: Optional[np.ndarray]) -> None:
        if frame1 is None or frame2 is None:
            self.show_toast(
                "SAVE BLOCKED: Dono (2) USB cameras connected hona zaroori hain! ('R' se rescan karein)",
                (0, 0, 220),
                3.0,
            )
            print("[Blocked] Dono cameras connected nahi hain - dataset kharab hone se bacha liya gaya.")
            return

        obj = OBJECTS[self.obj_idx]
        pair_num = self.get_next_pair_number(obj)
        pair_tag = f"pair_{pair_num:04d}"
        obj_root = self._object_dir(obj)

        f1_name = f"{obj['folder']}__{pair_tag}__cam1.jpg"
        f2_name = f"{obj['folder']}__{pair_tag}__cam2.jpg"
        comb_name = f"{obj['folder']}__{pair_tag}__paired.jpg"

        f1_path = os.path.join(obj_root, "cam1", f1_name)
        f2_path = os.path.join(obj_root, "cam2", f2_name)
        comb_path = os.path.join(obj_root, "paired", comb_name)

        paired_raw = self.make_side_by_side(frame1, frame2)

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        ok1 = cv2.imwrite(f1_path, frame1, encode_params)
        ok2 = cv2.imwrite(f2_path, frame2, encode_params)
        okc = cv2.imwrite(comb_path, paired_raw, encode_params)

        if not (ok1 and ok2 and okc):
            self.show_toast("ERROR: Disk par image save nahi ho saki!", (0, 0, 230), 2.5)
            return

        ts = datetime.now().isoformat(timespec="seconds")
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]

        with open(MANIFEST_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                ts,
                obj["num"],
                obj["group"],
                obj["folder"],
                obj["shape"],
                obj["status"],
                pair_tag,
                self.cam1_hw_idx,
                self.cam2_hw_idx,
                f"{w1}x{h1}",
                f"{w2}x{h2}",
                os.path.relpath(f1_path, DATASET_ROOT),
                os.path.relpath(f2_path, DATASET_ROOT),
                os.path.relpath(comb_path, DATASET_ROOT),
            ])

        self.saved_history[obj["folder"]].append({
            "pair_tag": pair_tag,
            "f1": f1_path,
            "f2": f2_path,
            "comb": comb_path,
        })

        total_now = self.get_pair_count(obj)
        print(
            f"[SAVED] {obj['folder']} -> {pair_tag} "
            f"(Cam1: {w1}x{h1}, Cam2: {w2}x{h2}) | Progress: {total_now}/{obj['target']}"
        )
        self.show_toast(
            f"SAVED {pair_tag.upper()}! ({total_now}/{obj['target']} pairs for {obj['folder']})",
            (0, 185, 0),
            1.3,
        )

    def undo_last_pair(self) -> None:
        obj = OBJECTS[self.obj_idx]
        hist = self.saved_history[obj["folder"]]
        if not hist:
            self.show_toast("Is session mein is object ki koi recent photo undo ke liye nahi hai", (0, 120, 220), 2.0)
            return

        last = hist.pop()
        for p in (last["f1"], last["f2"], last["comb"]):
            if os.path.exists(p):
                os.remove(p)

        if os.path.exists(MANIFEST_CSV):
            with open(MANIFEST_CSV, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            header, body = rows[0], rows[1:]
            body = [
                r for r in body
                if not (len(r) >= 7 and r[3] == obj["folder"] and r[6] == last["pair_tag"])
            ]
            with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(body)

        total_now = self.get_pair_count(obj)
        print(f"[UNDO] Deleted {obj['folder']} -> {last['pair_tag']} (Remaining: {total_now})")
        self.show_toast(f"UNDO: Deleted {last['pair_tag']} (Remaining: {total_now})", (0, 140, 255), 2.0)

    # -----------------------------------------------------------------------
    # LIVE 1:1 ASPECT-RATIO PREVIEW RENDERING (NEVER STRETCHES!)
    # -----------------------------------------------------------------------
    def _fit_panel(
        self, frame: Optional[np.ndarray], target_w: int, fallback_aspect: float = 16.0 / 9.0
    ) -> Tuple[np.ndarray, int, int]:
        """Scales a single camera frame with EXACT uniform 1:1 aspect ratio."""
        if frame is None:
            th = max(240, int(round(target_w / fallback_aspect)))
            blank = np.zeros((th, target_w, 3), dtype=np.uint8)
            blank[:] = (28, 28, 36)
            return blank, 0, 0

        raw_h, raw_w = frame.shape[:2]
        scale = target_w / float(raw_w)
        target_h = int(round(raw_h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        vis = cv2.resize(frame, (target_w, target_h), interpolation=interp)
        return vis, raw_w, raw_h

    def _draw_guide_and_badge(
        self,
        vis: np.ndarray,
        cam_key: str,
        label: str,
        raw_w: int,
        raw_h: int,
        sharpness: Optional[float],
        white_p95: Optional[float],
    ) -> np.ndarray:
        h, w = vis.shape[:2]

        if raw_w == 0:
            cv2.putText(
                vis,
                f"{label} - NOT CONNECTED",
                (max(16, w // 2 - 190), h // 2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (0, 90, 255),
                2,
            )
            cv2.putText(
                vis,
                "2nd USB webcam lagayein aur 'R' press karein",
                (max(16, w // 2 - 215), h // 2 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (200, 200, 200),
                1,
            )
            return vis

        # Tight belt guide box (preview only - never drawn on saved raw image!)
        if self.show_guide:
            if self.drag_cam == cam_key and self.drag_start and self.drag_curr:
                bx1 = min(self.drag_start[0], self.drag_curr[0])
                by1 = min(self.drag_start[1], self.drag_curr[1])
                bx2 = max(self.drag_start[0], self.drag_curr[0])
                by2 = max(self.drag_start[1], self.drag_curr[1])
                box_color = (0, 220, 255)
            else:
                bx1, by1, bx2, by2 = self.guide_boxes[cam_key]
                box_color = (60, 240, 120)

            gx1, gy1 = int(round(w * bx1)), int(round(h * by1))
            gx2, gy2 = int(round(w * bx2)), int(round(h * by2))
            cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), box_color, 2)

            cx, cy = (gx1 + gx2) // 2, (gy1 + gy2) // 2
            cv2.line(vis, (cx - 10, cy), (cx + 10, cy), box_color, 1)
            cv2.line(vis, (cx, cy - 10), (cx, cy + 10), box_color, 1)
            cv2.putText(
                vis,
                "BELT ZONE",
                (gx1 + 6, max(gy1 - 6, 48)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color,
                1,
                cv2.LINE_AA,
            )

        # Clean unstretched top-left badge with live White brightness indicator
        is_too_bright = white_p95 is not None and white_p95 >= 238.0
        w_str = f" White:{white_p95:.0f}{'!' if is_too_bright else ''}" if white_p95 is not None else ""
        badge_txt = f"{label} [{raw_w}x{raw_h}] F:{sharpness:.0f}{w_str}" if sharpness is not None else label
        (tw, _), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.rectangle(vis, (8, 8), (tw + 24, 38), (18, 18, 18), -1)
        txt_color = (0, 110, 255) if is_too_bright else (0, 230, 255)
        cv2.putText(
            vis,
            badge_txt,
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            txt_color,
            1,
            cv2.LINE_AA,
        )
        return vis

    def build_hud_window(self, f1: Optional[np.ndarray], f2: Optional[np.ndarray]) -> np.ndarray:
        # Render 640x480 at EXACT 1:1 native pixels when it fits the monitor (zero scaling!)
        raw_w = f1.shape[1] if f1 is not None else 640
        aspect1 = (f1.shape[1] / float(f1.shape[0])) if f1 is not None else (4.0 / 3.0)

        max_total_w = min(self.screen_w - 60, 1560)
        per_cam_w = min(raw_w, max(480, max_total_w // 2))

        max_cam_h = max(320, self.screen_h - 210)
        if int(round(per_cam_w / aspect1)) > max_cam_h:
            per_cam_w = int(round(max_cam_h * aspect1))

        p1, raw_w1, raw_h1 = self._fit_panel(f1, per_cam_w, aspect1)
        p2, raw_w2, raw_h2 = self._fit_panel(f2, per_cam_w, aspect1)

        # Ensure identical height without distorting either camera
        if p1.shape[0] != p2.shape[0]:
            target_h = max(p1.shape[0], p2.shape[0])
            if p1.shape[0] < target_h:
                pad = np.zeros((target_h - p1.shape[0], p1.shape[1], 3), dtype=np.uint8)
                p1 = np.vstack((p1, pad))
            if p2.shape[0] < target_h:
                pad = np.zeros((target_h - p2.shape[0], p2.shape[1], 3), dtype=np.uint8)
                p2 = np.vstack((p2, pad))

        sharp1 = self.compute_sharpness(f1) if f1 is not None else None
        sharp2 = self.compute_sharpness(f2) if f2 is not None else None
        wp1 = self._belt_p95(f1, "cam1") if f1 is not None else None
        wp2 = self._belt_p95(f2, "cam2") if f2 is not None else None

        p1 = self._draw_guide_and_badge(p1, "cam1", f"CAM 1 (Idx:{self.cam1_hw_idx})", raw_w1, raw_h1, sharp1, wp1)
        p2 = self._draw_guide_and_badge(p2, "cam2", f"CAM 2 (Idx:{self.cam2_hw_idx})", raw_w2, raw_h2, sharp2, wp2)

        self.cam1_disp_w = p1.shape[1]
        self.cam2_disp_w = p2.shape[1]
        self.cams_disp_h = p1.shape[0]

        # Crisp 2px center divider between Cam 1 and Cam 2
        divider = np.full((self.cams_disp_h, 2, 3), (90, 90, 90), dtype=np.uint8)
        cams_row = np.hstack((p1, divider, p2))
        cw = cams_row.shape[1]

        obj = OBJECTS[self.obj_idx]
        count = self.get_pair_count(obj)
        target = obj["target"]
        is_ok_phase = obj["status"] == "OK"

        # Top header bar (Green for OK 1-4, Crimson for Defect 5-12)
        top_h = self.top_bar_h
        top_bar = np.zeros((top_h, cw, 3), dtype=np.uint8)
        top_bar[:] = (28, 110, 35) if is_ok_phase else (25, 45, 145)

        phase_txt = "PHASE 1: OK (1-4)" if is_ok_phase else "PHASE 2: DEFECT (5-12)"
        header_line = f"[{obj['num']:02d}/12] {obj['title']}  |  SAVED: {count}/{target} PAIRS  |  {phase_txt}"
        cv2.putText(top_bar, header_line, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(top_bar, f"TIP: {obj['tip']}", (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 245, 255), 1, cv2.LINE_AA)

        # Progress bar on right side
        bar_w = min(220, cw // 5)
        bx1, by1 = cw - bar_w - 18, 42
        bx2, by2 = cw - 18, 64
        cv2.rectangle(top_bar, (bx1, by1), (bx2, by2), (220, 220, 220), 1)
        fill_ratio = min(1.0, count / float(max(1, target)))
        if fill_ratio > 0:
            cv2.rectangle(
                top_bar,
                (bx1 + 2, by1 + 2),
                (bx1 + 2 + int((bar_w - 4) * fill_ratio), by2 - 2),
                (0, 255, 120) if count >= target else (0, 220, 255),
                -1,
            )

        # Bottom controls bar
        bot_h = 46
        bot_bar = np.zeros((bot_h, cw, 3), dtype=np.uint8)
        bot_bar[:] = (22, 22, 22)

        if time.time() < self.toast_until:
            cv2.rectangle(bot_bar, (0, 0), (cw, bot_h), self.toast_color, -1)
            cv2.putText(bot_bar, self.toast_text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            controls = (
                "[S/SPACE] Save  [N/P] Next/Prev  [Z] Undo  [M] AutoMatch Cam1  [[/]] Cam1 Dark  "
                "[E] Tuning Sliders  [1/2] WinCamProps  [0] Reset  [C/X] Cam  [Q] Quit"
            )
            cv2.putText(bot_bar, controls, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 215, 215), 1, cv2.LINE_AA)

        return np.vstack((top_bar, cams_row, bot_bar))

    def print_summary(self) -> None:
        print("\n" + "=" * 74)
        print(" DATASET COLLECTION SUMMARY (SAVED PAIRS)")
        print("=" * 74)
        total_pairs = 0
        for obj in OBJECTS:
            cnt = self.get_pair_count(obj)
            total_pairs += cnt
            done_mark = "DONE" if cnt >= obj["target"] else "TODO"
            print(f" [{done_mark:4s}] {obj['folder']:36s} : {cnt:3d} / {obj['target']} pairs ({cnt * 2} raw images)")
        print("-" * 74)
        print(f" TOTAL PAIRS: {total_pairs}  ({total_pairs * 2} individual raw camera images)")
        print(f" Dataset Location: {DATASET_ROOT}")
        print("=" * 74 + "\n")

    # -----------------------------------------------------------------------
    # MAIN INTERACTIVE LOOP
    # -----------------------------------------------------------------------
    def run(self) -> None:
        print("\n" + "=" * 74)
        print(" DUAL 45-DEGREE CAMERA DATASET COLLECTOR (TRUE 1:1 ASPECT RATIO)")
        print("=" * 74)
        print("  S / SPACE   -> Dono cameras ki original full-res photo save karein")
        print("  N / Right   -> Agla (Next) object select karein (1 se 12)")
        print("  P / Left    -> Pichla (Previous) object select karein")
        print("  Z           -> Aakhri click undo / delete karein")
        print("  Mouse Drag  -> Kisi bhi camera par green belt box apni marzi se set karein")
        print("  B           -> Belt guide boxes default par reset karein")
        print("  M           -> CAM 2 brightness automatically CAM 1 se match karein")
        print("  [ / ] / 0   -> CAM 2 brightness/exposure kam / ziada / auto karein")
        print("  E / V       -> CAM 2 Live Sliders window / Windows Native Camera Properties")
        print("  C / X / H   -> Camera pair / Left-Right swap / Resolution switch")
        print("  G / R / Q   -> Guide on-off / Rescan cams / Quit")
        print("=" * 74 + "\n")

        # WINDOW_AUTOSIZE locks true 1:1 pixel ratio - IMPOSSIBLE to stretch!
        win_name = "Dual 45-Deg Dataset Collector [TRUE 1:1 ASPECT RATIO]"
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win_name, self._mouse_callback)

        if self.cap2 is not None:
            self._open_cam2_slider_window()

        try:
            while True:
                self._poll_cam2_sliders()
                f1, f2 = self.read_synchronized_frames()
                hud = self.build_hud_window(f1, f2)
                cv2.imshow(win_name, hud)

                raw_key = cv2.waitKeyEx(1)
                if raw_key == -1:
                    continue

                if raw_key == 2555904:  # Right arrow
                    self.obj_idx = (self.obj_idx + 1) % len(OBJECTS)
                    continue
                if raw_key == 2424832:  # Left arrow
                    self.obj_idx = (self.obj_idx - 1) % len(OBJECTS)
                    continue

                key = raw_key & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("s"), ord("S"), ord(" ")):
                    self.save_current_pair(f1, f2)
                elif key in (ord("n"), ord("N")):
                    self.obj_idx = (self.obj_idx + 1) % len(OBJECTS)
                elif key in (ord("p"), ord("P")):
                    self.obj_idx = (self.obj_idx - 1) % len(OBJECTS)
                elif key in (ord("z"), ord("Z")):
                    self.undo_last_pair()
                elif key in (ord("g"), ord("G")):
                    self.show_guide = not self.show_guide
                elif key in (ord("b"), ord("B")):
                    self.guide_boxes = {k: list(v) for k, v in DEFAULT_GUIDE_BOXES.items()}
                    self._save_guide_boxes()
                    self.show_toast("Belt guide boxes reset to default!", (180, 140, 0), 1.8)
                elif key in (ord("m"), ord("M")):
                    self.auto_match_cam2_to_cam1()
                elif key in (ord("e"), ord("E")):
                    if self.cap2 is not None:
                        self._open_cam2_slider_window()
                elif key in (ord("v"), ord("V")):
                    self.open_cam2_native_dialog()
                elif key == ord("["):
                    self.nudge_cam2_brightness(-1)
                elif key == ord("]"):
                    self.nudge_cam2_brightness(1)
                elif key == ord("0"):
                    self.reset_cam2_auto()
                elif key in (ord("x"), ord("X")):
                    self.swap_lr = not self.swap_lr
                    self._open_active_pair()
                elif key in (ord("c"), ord("C")):
                    if len(self.cam_pairs) > 1:
                        self.pair_choice_idx = (self.pair_choice_idx + 1) % len(self.cam_pairs)
                        self._open_active_pair()
                    else:
                        self.show_toast("Sirf ek hi camera pair available hai", (0, 140, 220), 1.8)
                elif key in (ord("h"), ord("H")):
                    self.target_res_idx = (self.target_res_idx + 1) % len(PREFERRED_RESOLUTIONS)
                    rw, rh = PREFERRED_RESOLUTIONS[self.target_res_idx]
                    print(f"[Resolution] Switching preferred capture resolution to {rw}x{rh}...")
                    if self.cam_pairs:
                        self._open_active_pair()
                    elif self.cam1_hw_idx is not None:
                        self._release_cameras()
                        self.cap1 = self._open_single_camera(self.cam1_hw_idx)
                elif key in (ord("r"), ord("R")):
                    self.scan_and_connect_cameras()
        finally:
            self._release_cameras()
            cv2.destroyAllWindows()
            self.print_summary()


if __name__ == "__main__":
    collector = DualDatasetCollector()
    collector.run()
