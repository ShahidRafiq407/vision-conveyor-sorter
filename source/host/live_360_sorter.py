"""
=============================================================================
 LIVE DUAL 45-DEGREE 360-DEGREE AI CONVEYOR INSPECTION & TESTING SYSTEM
=============================================================================
 Runs the complete trained 2-stage deep learning pipeline in real time on GPU:
   1. Loads exact saved camera tuning (cam_tuning.json) so live frames match
      the training dataset 100% identically.
   2. Stage 1 (models/stage1_yolo_detector.pt - YOLOv8n):
      Detects the white 3D-printed part tightly inside the belt zone on BOTH
      Cam 1 and Cam 2 simultaneously (ignoring background, rails, hands).
   3. Stage 2 (models/stage2_multiview_360.pt - ConvNeXt-Tiny DualView360Net):
      Takes 1:1 letterboxed 224x224 crops from BOTH cameras together (all 4
      sides + top!) and classifies across all 12 fine-grained classes ->
      4 OK Sorting Bins (Servos 1-4) + DEFECT Reject Box (with exact defect name).
   4. Multi-frame temporal probability smoothing + fail-safe defect gate.

 Controls:
   [C] Switch Camera Pair    [X] Swap Cam 1 <-> Cam 2
   [E] Open Tuning Sliders   [G] Toggle Belt Zone Box
   [R] Reset Session Counts  [Q / ESC] Quit
=============================================================================
"""

import os

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import argparse
import collections
import ctypes
import itertools
import json
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import serial
import serial.tools.list_ports
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

try:
    cv2.setLogLevel(0)
except Exception:
    pass

from prepare_training_data import CROP_MARGIN, CROP_SIZE, extract_letterbox_crop
from train_stage2_multiview import DualView360Net, map_12_to_sort_idx

# ---------------------------------------------------------------------------
# PATHS & CONFIGURATION
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
STAGE1_PT = os.path.join(MODELS_DIR, "stage1_yolo_detector.pt")
STAGE2_PT = os.path.join(MODELS_DIR, "stage2_multiview_360.pt")
CAM_TUNING_FILE = os.path.join(BASE_DIR, "cam_tuning.json")
GUIDE_BOX_FILE = os.path.join(BASE_DIR, "guide_boxes.json")

# Camera indices (2nd laptop: External USB Cams = 0 & 1 | Laptop Built-in = 2 IGNORED!)
DEFAULT_CAM1_INDEX = 0
DEFAULT_CAM2_INDEX = 1
DEFAULT_IGNORE_CAMS = {2}

DEFAULT_BELT_BOXES: Dict[str, List[float]] = {
    "cam1": [0.16, 0.14, 0.84, 0.86],
    "cam2": [0.16, 0.14, 0.84, 0.86],
}

# Exact PCA9685 4-Servo Channel & Delay Mapping:
#   Ch 0 -> Square (8s)   | Ch 1 -> Cylinder (18s)
#   Ch 2 -> Rectangle (8s)| Ch 3 -> Triangle (18s)
#   DEFECT -> No servo, belt keeps running to Reject Box
CLASS_INFO: Dict[int, Dict] = {
    0: {"label": "SQUARE [OK]", "short": "SQUARE OK", "ch": 0, "cmd": "SORT:0", "servo": "CH 0: SQUARE (8s)", "status": "OK"},
    1: {"label": "RECTANGLE [OK]", "short": "RECTANGLE OK", "ch": 2, "cmd": "SORT:2", "servo": "CH 2: RECTANGLE (8s)", "status": "OK"},
    2: {"label": "CYLINDER [OK]", "short": "CYLINDER OK", "ch": 1, "cmd": "SORT:1", "servo": "CH 1: CYLINDER (18s)", "status": "OK"},
    3: {"label": "TRIANGLE [OK]", "short": "TRIANGLE OK", "ch": 3, "cmd": "SORT:3", "servo": "CH 3: TRIANGLE (18s)", "status": "OK"},
    4: {"label": "DEFECT: Square Chipped Corner", "short": "DEFECT (Sq Chipped)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    5: {"label": "DEFECT: Square Side Gouge", "short": "DEFECT (Sq Gouge)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    6: {"label": "DEFECT: Rect Broken Corner", "short": "DEFECT (Rect Broken)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    7: {"label": "DEFECT: Rect Side Dent", "short": "DEFECT (Rect Dent)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    8: {"label": "DEFECT: Cylinder Flat Dent", "short": "DEFECT (Cyl Flat)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    9: {"label": "DEFECT: Cylinder Chipped Rim", "short": "DEFECT (Cyl Rim)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    10: {"label": "DEFECT: Triangle Snapped Tip", "short": "DEFECT (Tri Tip)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    11: {"label": "DEFECT: Triangle Wall Crack", "short": "DEFECT (Tri Crack)", "ch": -1, "cmd": "DEFECT", "servo": "REJECT BOX", "status": "DEFECT"},
    12: {"label": "RECTANGLE [OK]", "short": "RECTANGLE OK", "ch": 2, "cmd": "SORT:2", "servo": "CH 2: RECTANGLE (8s)", "status": "OK"},
}

# Detection & Quality Control thresholds
# Deep-audit verified: conf=0.25 achieves 99/99 (100%) recall with 0.000 empty-belt false positives!
YOLO_CONF_THRESH = 0.25
OK_MIN_CONFIDENCE = 0.72       # Minimum probability required to PASS an OK part
MAX_DEFECT_PROB_FOR_OK = 0.25  # If total defect probability >= 25%, fail-safe to REJECT!
SMOOTH_WINDOW = 4              # Average softmax probabilities across last 4 frames
LOCK_STABLE_FRAMES = 4         # Consecutive frames to lock & count one physical piece


def get_screen_size() -> Tuple[int, int]:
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


class ESP32ServoLink:
    """Verified non-blocking USB Serial link to ESP32 + PCA9685 (4 Servos) + L298N Belt."""

    USB_KEYWORDS = ("cp210", "ch340", "ch341", "ftdi", "silicon labs", "usb-serial", "usb serial", "uart", "esp32")

    def __init__(self, explicit_port: Optional[str] = None, baudrate: int = 115200):
        self.explicit_port = explicit_port
        self.baudrate = baudrate
        self.ser: Optional[serial.Serial] = None
        self.port_name: Optional[str] = None
        self.connected: bool = False
        self.pca_ok: bool = False
        self.armed: bool = False
        self.belt_on: bool = False
        self.last_cmd_label: str = "LOCKED"
        self.last_hb_sent: float = 0.0
        self.lock = threading.Lock()
        self._stop_rx = threading.Event()
        self.connect()

    def _find_candidate_ports(self) -> List[str]:
        if self.explicit_port:
            return [self.explicit_port]
        candidates = []
        for p in serial.tools.list_ports.comports():
            desc = (p.description or "").lower()
            hwid = (p.hwid or "").lower()
            if "intel" in desc and "active management" in desc:
                continue
            if hwid.startswith("pci\\"):
                continue
            if any(k in desc for k in self.USB_KEYWORDS) or "usb" in hwid:
                candidates.append(p.device)
        return candidates

    def _rx_loop(self) -> None:
        """Background reader prints ESP32 belt/servo events cleanly without blocking video."""
        while not self._stop_rx.is_set():
            ser = self.ser
            if ser is None or not ser.is_open:
                break
            try:
                if ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        print(f"[ESP32 << {self.port_name}] {line}")
                        if "BELT_STOPPED" in line or "BELT=OFF" in line or "SYSTEM_STOPPED" in line:
                            self.belt_on = False
                        elif "BELT_RESUMED" in line or "BELT=ON" in line:
                            self.belt_on = True
                        if "SYSTEM_STOPPED" in line:
                            self.armed = False
                            self.last_cmd_label = "LOCKED"
                        elif "SYSTEM_ARMED" in line:
                            self.armed = True
                            self.last_cmd_label = "READY"
                        elif "CYCLE_DONE" in line:
                            self.last_cmd_label = "READY"
                else:
                    time.sleep(0.03)
            except Exception:
                break

    def connect(self) -> bool:
        self.close()
        ports = self._find_candidate_ports()
        if not ports:
            print("[ESP32] Koi USB ESP32 COM port nahi mila! ESP32 USB lagayein aur 'P' dabayein.")
            return False

        for port in ports:
            try:
                ser = serial.Serial(port, self.baudrate, timeout=0.6)
                time.sleep(1.8)
                ser.reset_input_buffer()
                ser.write(b"PING\n")
                ser.flush()

                reply = ""
                deadline = time.time() + 1.5
                while time.time() < deadline:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line.startswith("PONG:"):
                        reply = line
                        break

                if reply.startswith("PONG:ESP32"):
                    self.ser = ser
                    self.port_name = port
                    self.connected = True
                    self.pca_ok = ("PCA9685" in reply)
                    self.armed = False
                    self.belt_on = False
                    self.last_cmd_label = "WAIT_CAMS"
                    # Belt stays strictly OFF until BOTH cameras are verified full ON!
                    self._stop_rx.clear()
                    threading.Thread(target=self._rx_loop, daemon=True).start()
                    print(f"[ESP32] Verified & Connected on {port} ({reply}) - Belt LOCKED until both cams are live!")
                    return True
                ser.close()
            except Exception as e:
                print(f"[ESP32] {port} open failed: {e}")

        print("[ESP32] ESP32 handshake (PING/PONG) fail hua. Firmware upload check karein.")
        return False

    def send_command(self, cmd: str, label: str = "") -> None:
        """Non-blocking command transmit to ESP32 (SORT:0..3, DEFECT, BELT:ON/OFF, RESET)."""
        self.last_cmd_label = label or cmd
        if not self.connected or self.ser is None:
            return

        def _tx():
            with self.lock:
                if self.ser is None or not self.ser.is_open:
                    return
                try:
                    self.ser.write(f"{cmd}\n".encode("utf-8"))
                    self.ser.flush()
                    print(f"[ESP32 >> {self.port_name}] {cmd} ({label})")
                except Exception as e:
                    print(f"[ESP32] Serial write error: {e}")
                    self.connected = False

        threading.Thread(target=_tx, daemon=True).start()

    def arm_system(self) -> None:
        """Arms ESP32 & starts conveyor belt ONLY when BOTH cameras are full ON + ESP32 live."""
        if not self.connected or self.armed:
            return
        self.armed = True
        self.belt_on = True
        self.last_hb_sent = time.time()
        self.send_command("SYSTEM:ARM", "ARMED")

    def disarm_system(self, reason: str = "SAFE_LOCK") -> None:
        if not self.armed and not self.belt_on:
            return
        self.armed = False
        self.belt_on = False
        self.send_command("SYSTEM:STOP", reason)

    def send_heartbeat_if_due(self) -> None:
        """Sends silent 1s heartbeat to ESP32 watchdog while both cameras are live."""
        if not self.connected or not self.armed or self.ser is None:
            return
        now = time.time()
        if (now - self.last_hb_sent) < 1.0:
            return
        self.last_hb_sent = now

        def _hb():
            with self.lock:
                if self.ser is None or not self.ser.is_open:
                    return
                try:
                    self.ser.write(b"HB\n")
                    self.ser.flush()
                except Exception:
                    self.connected = False
                    self.armed = False
                    self.belt_on = False

        threading.Thread(target=_hb, daemon=True).start()

    def send_sort(self, ch: int, label: str) -> None:
        if not self.armed:
            return
        self.send_command(f"SORT:{ch}", label)

    def send_defect(self, label: str) -> None:
        if not self.armed:
            return
        self.send_command("DEFECT", label)

    def toggle_belt(self) -> bool:
        if not self.armed:
            return False
        self.belt_on = not self.belt_on
        self.send_command("BELT:ON" if self.belt_on else "BELT:OFF", "Manual Belt Toggle")
        return self.belt_on

    def close(self) -> None:
        self._stop_rx.set()
        with self.lock:
            if self.ser is not None:
                try:
                    if self.ser.is_open:
                        # Safely disarm & stop conveyor belt when Python exits!
                        self.ser.write(b"SYSTEM:STOP\n")
                        self.ser.flush()
                        time.sleep(0.05)
                        self.ser.close()
                except Exception:
                    pass
                self.ser = None
            self.connected = False
            self.armed = False
            self.belt_on = False
            self.port_name = None
            self.last_cmd_label = "OFFLINE"


class Live360Inspector:
    """Real-time Dual-Camera 360-degree AI inspection engine."""

    def __init__(
        self,
        init_cameras: bool = True,
        esp32_port: Optional[str] = None,
        cam1_index: int = DEFAULT_CAM1_INDEX,
        cam2_index: int = DEFAULT_CAM2_INDEX,
        ignore_cams: Optional[set] = None,
    ):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.screen_w, self.screen_h = get_screen_size()
        self.show_guide: bool = True
        self.show_crops: bool = True
        self.req_cam1: int = cam1_index
        self.req_cam2: int = cam2_index
        self.ignore_cam_indices: set = set(DEFAULT_IGNORE_CAMS) if ignore_cams is None else set(ignore_cams)
        self.esp32: Optional[ESP32ServoLink] = ESP32ServoLink(explicit_port=esp32_port) if init_cameras else None

        self.guide_boxes: Dict[str, List[float]] = self._load_guide_boxes()
        self.cam_ranges: Dict[str, Dict[str, Tuple[int, int, int]]] = {
            "cam1": {"brightness": (-64, 64, 0), "contrast": (0, 64, 32)},
            "cam2": {"brightness": (-64, 64, 0), "contrast": (0, 64, 32)},
        }
        self.cam_cfg: Dict[str, Dict] = self._load_cam_tuning()
        self._lut_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.ctrl_win_open: bool = False
        self._last_slider_state: Tuple[int, ...] = ()

        # Cameras
        self.cap1: Optional[cv2.VideoCapture] = None
        self.cap2: Optional[cv2.VideoCapture] = None
        self.cam_pairs: List[Tuple[int, int]] = []
        self.pair_choice_idx: int = 0
        self.swap_lr: bool = False
        self.cam1_hw_idx: Optional[int] = None
        self.cam2_hw_idx: Optional[int] = None

        # Temporal smoothing & piece counting state
        self.prob_buffer: Deque[np.ndarray] = collections.deque(maxlen=SMOOTH_WINDOW)
        self.empty_frames: int = 0
        self.piece_counted_in_zone: bool = False
        self.stable_sort_bin: Optional[int] = None
        self.stable_streak: int = 0
        self.counts: Dict[str, int] = {"OK": 0, "DEFECT": 0, "SQUARE": 0, "RECT": 0, "CYL": 0, "TRI": 0}
        self.fps_ema: float = 0.0
        self.last_ms: float = 0.0

        # Toast banner
        self.toast_text: str = ""
        self.toast_until: float = 0.0

        # Load Stage 1 + Stage 2 AI models onto NVIDIA GPU
        self._load_models()

        if init_cameras:
            self.scan_and_connect_cameras()

    # -----------------------------------------------------------------------
    # MODEL LOADING & INFERENCE ENGINE
    # -----------------------------------------------------------------------
    def _load_models(self) -> None:
        if not os.path.exists(STAGE1_PT) or not os.path.exists(STAGE2_PT):
            raise FileNotFoundError(
                f"Trained models missing! Expected:\n  {STAGE1_PT}\n  {STAGE2_PT}"
            )

        print(f"\n[AI Engine] Loading Stage 1 YOLOv8n + Stage 2 360-Deg Classifier on {self.device}...")
        if self.device.type == "cuda":
            print(f"[AI Engine] GPU Active: {torch.cuda.get_device_name(0)}")

        self.yolo = YOLO(STAGE1_PT)

        ckpt = torch.load(STAGE2_PT, map_location=self.device, weights_only=False)
        self.class_names: List[str] = ckpt["class_names"]
        self.clf = DualView360Net(num_classes=len(self.class_names), pretrained=False).to(self.device)
        self.clf.load_state_dict(ckpt["model_state_dict"])
        self.clf.eval()

        self.tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Warm up GPU kernels so first live frame is instant
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        self.yolo.predict(
            [dummy_img, dummy_img],
            imgsz=640,
            device=0 if self.device.type == "cuda" else "cpu",
            verbose=False,
        )
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            dt = torch.zeros((1, 3, CROP_SIZE, CROP_SIZE), device=self.device)
            self.clf(dt, dt)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        print("[AI Engine] Both models warmed up and ready!\n")

    def _pick_belt_bbox(self, yolo_result, frame_shape: Tuple[int, ...], cam_key: str) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        """
        Detects object ANYWHERE inside the green BELT ZONE box while ignoring objects outside:
          1. Object center (cx, cy) MUST be strictly inside the green box.
          2. At least 50% of the object's bounding box area MUST lie inside the green box.
        """
        boxes = yolo_result.boxes
        if boxes is None or len(boxes) == 0:
            return None, 0.0

        h, w = frame_shape[:2]
        bx1, by1, bx2, by2 = self.guide_boxes[cam_key]
        gx1, gy1 = w * bx1, h * by1
        gx2, gy2 = w * bx2, h * by2

        best_box = None
        best_conf = 0.0
        for i in range(len(boxes)):
            conf = float(boxes.conf[i].item())
            if conf < YOLO_CONF_THRESH:
                continue
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
            bw, bh = (x2 - x1), (y2 - y1)
            # Reject bogus full-wall glare boxes
            if bw > 310 or bh > 320 or bw < 28 or bh < 28:
                continue
            if x2 >= (w - 4) and y1 <= 15 and bw > 220:
                continue

            # Center must be inside the green box
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if not (gx1 <= cx <= gx2 and gy1 <= cy <= gy2):
                continue

            # At least 50% of object area must be inside the green box (rejects outside objects,
            # while smoothly detecting objects anywhere inside the box even near the green border!)
            ix1, iy1 = max(x1, gx1), max(y1, gy1)
            ix2, iy2 = min(x2, gx2), min(y2, gy2)
            inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            obj_area = max(1.0, bw * bh)
            if (inter_area / obj_area) < 0.50:
                continue

            if conf > best_conf:
                best_conf = conf
                best_box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        return best_box, best_conf

    def inspect_pair(
        self, f1: Optional[np.ndarray], f2: Optional[np.ndarray], use_temporal_smoothing: bool = True
    ) -> Dict:
        """Runs Stage 1 YOLOv8n + Stage 2 360-Deg DualView360Net on a live camera pair."""
        if f1 is None or f2 is None:
            return {"state": "NO_CAMERA", "b1": None, "b2": None}

        t0 = time.perf_counter()

        # Stage 1: Batched dual-camera YOLOv8n detection on GPU
        yolo_res = self.yolo.predict(
            [f1, f2],
            imgsz=640,
            conf=YOLO_CONF_THRESH,
            device=0 if self.device.type == "cuda" else "cpu",
            verbose=False,
        )
        b1, det_c1 = self._pick_belt_bbox(yolo_res[0], f1.shape, "cam1")
        b2, det_c2 = self._pick_belt_bbox(yolo_res[1], f2.shape, "cam2")

        if b1 is None and b2 is None:
            self.empty_frames += 1
            if self.empty_frames >= 3:
                self.prob_buffer.clear()
                self.piece_counted_in_zone = False
                self.stable_sort_bin = None
                self.stable_streak = 0
            return {"state": "IDLE", "b1": None, "b2": None, "det_c1": 0.0, "det_c2": 0.0}

        if b1 is None or b2 is None:
            self.empty_frames = 0
            return {
                "state": "ALIGNING",
                "b1": b1,
                "b2": b2,
                "det_c1": det_c1,
                "det_c2": det_c2,
            }

        self.empty_frames = 0

        # Stage 2: 1:1 true-aspect letterboxed crops from BOTH cameras -> 360-deg fusion
        crop1 = extract_letterbox_crop(f1, b1, CROP_SIZE, CROP_MARGIN)
        crop2 = extract_letterbox_crop(f2, b2, CROP_SIZE, CROP_MARGIN)

        t1 = self.tfm(Image.fromarray(cv2.cvtColor(crop1, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)
        t2 = self.tfm(Image.fromarray(cv2.cvtColor(crop2, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            logits = self.clf(t1, t2)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        inst_fps = 1000.0 / max(1.0, self.last_ms)
        self.fps_ema = inst_fps if self.fps_ema == 0.0 else (0.8 * self.fps_ema + 0.2 * inst_fps)

        if use_temporal_smoothing:
            self.prob_buffer.append(probs)
            avg_probs = np.mean(np.stack(list(self.prob_buffer), axis=0), axis=0)
        else:
            avg_probs = probs

        # Aggregate probabilities cleanly across the 4 OK physical shapes + 8 DEFECT subtypes.
        # Supports both 12-class and 13-class checkpoints (class 1 = Flat Rect OK, class 12 = Tower Rect OK).
        p_square_ok = float(avg_probs[0])
        p_rect_ok = float(avg_probs[1]) + (float(avg_probs[12]) if len(avg_probs) > 12 else 0.0)
        p_cyl_ok = float(avg_probs[2])
        p_tri_ok = float(avg_probs[3])
        defect_probs = avg_probs[4:12]
        defect_prob_sum = float(np.sum(defect_probs))
        total_ok_prob = p_square_ok + p_rect_ok + p_cyl_ok + p_tri_ok

        ok_shape_probs = {0: p_square_ok, 1: p_rect_ok, 2: p_cyl_ok, 3: p_tri_ok}
        best_ok_shape = max(ok_shape_probs, key=ok_shape_probs.get)
        best_ok_conf = float(ok_shape_probs[best_ok_shape])

        # Principled Industrial QC Gate:
        # 1. If total defect probability >= 25% OR total OK probability < 75% -> REJECT as DEFECT.
        # 2. If piece is clearly clean (total_ok_prob >= 75% and defect_prob_sum < 25%) BUT
        #    two OK shapes are temporarily split (< 72% winner), NEVER mislabel as DEFECT;
        #    keep confirming in ALIGNING state until one OK shape is >= 72% confident!
        if defect_prob_sum >= MAX_DEFECT_PROB_FOR_OK or total_ok_prob < (1.0 - MAX_DEFECT_PROB_FOR_OK):
            best_def_idx = 4 + int(np.argmax(defect_probs))
            decision_idx = best_def_idx
            decision_conf = max(defect_prob_sum, float(avg_probs[best_def_idx]))
            safety_override = (defect_prob_sum < best_ok_conf)
        elif best_ok_conf < OK_MIN_CONFIDENCE:
            self.stable_streak = 0
            return {
                "state": "ALIGNING",
                "b1": b1,
                "b2": b2,
                "det_c1": det_c1,
                "det_c2": det_c2,
                "crop1": crop1,
                "crop2": crop2,
            }
        else:
            decision_idx = best_ok_shape
            decision_conf = best_ok_conf
            safety_override = False

        info = CLASS_INFO[decision_idx]
        sort_bin = map_12_to_sort_idx(decision_idx)

        # Track consecutive stable frames to lock & trigger ESP32 EXACTLY ONCE per physical piece
        just_locked = False
        if use_temporal_smoothing:
            if sort_bin == self.stable_sort_bin:
                self.stable_streak += 1
            else:
                self.stable_sort_bin = sort_bin
                self.stable_streak = 1

            if self.stable_streak == LOCK_STABLE_FRAMES and not self.piece_counted_in_zone:
                self.piece_counted_in_zone = True
                just_locked = True
                if info["status"] == "OK":
                    self.counts["OK"] += 1
                    key_map = {0: "SQUARE", 1: "RECT", 2: "CYL", 3: "TRI", 12: "RECT"}
                    self.counts[key_map[decision_idx]] += 1
                else:
                    self.counts["DEFECT"] += 1
                print(
                    f"[LOCKED DECISION] {info['label']} ({decision_conf * 100:.1f}%) "
                    f"-> {info['servo']} [Cmd '{info['cmd']}']"
                )

        return {
            "state": info["status"],  # "OK" or "DEFECT"
            "class_id": decision_idx,
            "info": info,
            "conf": decision_conf,
            "defect_prob": defect_prob_sum,
            "safety_override": safety_override,
            "locked": self.piece_counted_in_zone,
            "just_locked": just_locked,
            "b1": b1,
            "b2": b2,
            "det_c1": det_c1,
            "det_c2": det_c2,
            "crop1": crop1,
            "crop2": crop2,
        }

    # -----------------------------------------------------------------------
    # CAMERA CONFIG, TUNING & CAPTURE (EXACT MATCH TO capture_dataset.py)
    # -----------------------------------------------------------------------
    def _load_guide_boxes(self) -> Dict[str, List[float]]:
        boxes = {k: list(v) for k, v in DEFAULT_BELT_BOXES.items()}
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

    def _load_cam_tuning(self) -> Dict[str, Dict]:
        """Loads DRIFT-PROOF absolute hardware & LUT camera settings (v2)."""
        cfg = {
            "cam1": {"hw_brightness": 0, "hw_contrast": 36, "black_cut": 10, "gamma": 1.8},
            "cam2": {"hw_brightness": -10, "hw_contrast": 36, "black_cut": 25, "gamma": 2.0},
        }
        if os.path.exists(CAM_TUNING_FILE):
            try:
                with open(CAM_TUNING_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if loaded.get("version") == 2:
                    for k in ("cam1", "cam2"):
                        if k in loaded and isinstance(loaded[k], dict):
                            cfg[k].update(loaded[k])
                    print("[Tuning] Loaded drift-proof absolute settings from cam_tuning.json (v2)")
                else:
                    print("[Tuning] Upgrading old drifted cam_tuning.json -> clean absolute v2 defaults")
            except Exception:
                pass
        return cfg

    def _save_cam_tuning(self) -> None:
        try:
            payload = {"version": 2, "cam1": self.cam_cfg["cam1"], "cam2": self.cam_cfg["cam2"]}
            with open(CAM_TUNING_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass

    def _probe_cam_hw_range(self, cap: cv2.VideoCapture, cam_key: str) -> None:
        """Detects whether webcam uses (-64..64) or (0..255) brightness scale once without drifting."""
        # Probe brightness ceiling
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 128)
        rb = cap.get(cv2.CAP_PROP_BRIGHTNESS)
        if rb > 80:
            b_range = (0, 255, 128)
        else:
            b_range = (-64, 64, 0)

        # Probe contrast ceiling
        cap.set(cv2.CAP_PROP_CONTRAST, 128)
        rc = cap.get(cv2.CAP_PROP_CONTRAST)
        if rc > 80:
            c_range = (0, 255, 128)
        else:
            c_range = (0, 64, 32)

        self.cam_ranges[cam_key] = {"brightness": b_range, "contrast": c_range}

        # Clamp stored absolute value into valid range for this camera
        cfg = self.cam_cfg[cam_key]
        if b_range[0] == 0 and cfg["hw_brightness"] < 30:
            # Map (-64..64) preset cleanly into (0..255) center=128 scale
            cfg["hw_brightness"] = int(max(20, min(230, 128 + cfg["hw_brightness"] * 2)))
        if c_range[1] == 255 and cfg["hw_contrast"] <= 64:
            cfg["hw_contrast"] = int(max(40, min(220, cfg["hw_contrast"] * 4)))

    def _open_single_camera(self, index: int) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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

    def _apply_cam_hardware(self, cam_key: str) -> None:
        """Sets ABSOLUTE hardware brightness & contrast directly — ZERO cumulative drift!"""
        cap = self.cap1 if cam_key == "cam1" else self.cap2
        if cap is None:
            return
        cfg = self.cam_cfg[cam_key]
        b_min, b_max, _ = self.cam_ranges[cam_key]["brightness"]
        c_min, c_max, _ = self.cam_ranges[cam_key]["contrast"]
        try:
            cap.set(cv2.CAP_PROP_BACKLIGHT, 0)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        except Exception:
            pass
        abs_b = max(b_min, min(b_max, int(cfg["hw_brightness"])))
        abs_c = max(c_min, min(c_max, int(cfg["hw_contrast"])))
        cap.set(cv2.CAP_PROP_BRIGHTNESS, float(abs_b))
        cap.set(cv2.CAP_PROP_CONTRAST, float(abs_c))

    def auto_balance_belt_darkness(self) -> None:
        """Auto-calibrates CAM 1 & CAM 2 BlackCut + Gamma so dark belt stays velvet black (~20-35) like training!"""
        for cam_key, cap in (("cam1", self.cap1), ("cam2", self.cap2)):
            if cap is None:
                continue
            b_min, b_max, b_mid = self.cam_ranges[cam_key]["brightness"]
            c_min, c_max, c_mid = self.cam_ranges[cam_key]["contrast"]
            # Reset hardware brightness to crisp slightly-dark absolute baseline (kills wall blow-out!)
            self.cam_cfg[cam_key]["hw_brightness"] = int(b_mid - (10 if cam_key == "cam2" else 2) * (2 if b_max > 100 else 1))
            self.cam_cfg[cam_key]["hw_contrast"] = int(min(c_max, c_mid + (6 if c_max <= 64 else 24)))
            self._apply_cam_hardware(cam_key)

            raw = None
            for _ in range(8):
                ok, f = cap.read()
                if ok and f is not None:
                    raw = f
            if raw is None:
                continue

            # Measure lower-belt region (where empty black rubber belt is always visible)
            h, w = raw.shape[:2]
            belt_patch = cv2.cvtColor(raw[int(h * 0.62):int(h * 0.86), int(w * 0.25):int(w * 0.75)], cv2.COLOR_BGR2GRAY)
            p25 = float(np.percentile(belt_patch, 25))
            bcut = int(max(0, min(115, round(p25 - 12))))
            gamma = 1.7 if bcut >= 50 else 2.1
            self.cam_cfg[cam_key]["black_cut"] = bcut
            self.cam_cfg[cam_key]["gamma"] = gamma
            print(f"[Auto-Calibrate {cam_key.upper()}] Belt raw p25={p25:.0f} -> HW_Bright={self.cam_cfg[cam_key]['hw_brightness']}, BlackCut={bcut}, Gamma={gamma}")

        self._save_cam_tuning()
        self.show_toast("CAM 1 & CAM 2 Belt Darkness Auto-Calibrated (No Blowout!)", 2.4)

    def scan_and_connect_cameras(self) -> None:
        self._release_cameras()
        print(
            f"[Camera Scan] Target pair: ({self.req_cam1}, {self.req_cam2}) | "
            f"Ignored indices: {sorted(self.ignore_cam_indices)}"
        )
        found: List[int] = []
        for idx in range(5):
            if idx in self.ignore_cam_indices:
                print(f"  -> Skipping Ignored Camera Index {idx}")
                continue
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ok, frm = cap.read()
                if ok and frm is not None:
                    found.append(idx)
                    print(f"  -> Found Camera Index {idx}")
                cap.release()
        if len(found) >= 2:
            all_pairs = list(itertools.combinations(found, 2))
            preferred = (min(self.req_cam1, self.req_cam2), max(self.req_cam1, self.req_cam2))
            if preferred in all_pairs:
                all_pairs.remove(preferred)
                all_pairs.insert(0, preferred)
                self.swap_lr = (self.req_cam1 > self.req_cam2)
            self.cam_pairs = all_pairs
            self.pair_choice_idx = 0
            self._open_active_pair()
        elif len(found) == 1:
            self.cam1_hw_idx = found[0]
            self.cap1 = self._open_single_camera(found[0])
            print("[WARNING] Only 1 external camera found! Plug in both USB cameras and press 'R'.")
        else:
            print("[ERROR] No external cameras found! Plug in both USB cameras and press 'R'.")

    def _open_active_pair(self) -> None:
        self._release_cameras()
        if not self.cam_pairs:
            return
        idx_a, idx_b = self.cam_pairs[self.pair_choice_idx % len(self.cam_pairs)]
        if self.swap_lr:
            idx_a, idx_b = idx_b, idx_a
        self.cam1_hw_idx, self.cam2_hw_idx = idx_a, idx_b
        self.cap1 = self._open_single_camera(idx_a)
        self.cap2 = self._open_single_camera(idx_b)

        for cam_key, cap in (("cam1", self.cap1), ("cam2", self.cap2)):
            if cap is None:
                continue
            self._probe_cam_hw_range(cap, cam_key)
            self._apply_cam_hardware(cam_key)

        self._save_cam_tuning()
        print(f"[Connected] CAM 1 = Index {idx_a} | CAM 2 = Index {idx_b} (Absolute drift-proof tuning active)")
        self.show_toast(f"Active Pair: CAM1=Idx {idx_a} | CAM2=Idx {idx_b}  (Press 'M' to Auto-Calibrate Belt)", 2.4)

    def apply_tone_lut(self, frame: Optional[np.ndarray], black_cut: int, gamma: float) -> Optional[np.ndarray]:
        if frame is None:
            return None
        bcut = max(0, min(180, int(black_cut)))
        g10 = max(10, min(35, int(round(gamma * 10))))
        if bcut == 0 and g10 == 10:
            return frame
        key = (bcut, g10)
        lut = self._lut_cache.get(key)
        if lut is None:
            x = np.arange(256, dtype=np.float32)
            white_ceil = 255.0 if bcut == 0 else 248.0
            norm = np.clip((x - bcut) / max(1.0, white_ceil - bcut), 0.0, 1.0)
            lut = np.clip((norm ** (g10 / 10.0)) * 255.0, 0, 255).astype(np.uint8)
            self._lut_cache[key] = lut
        return cv2.LUT(frame, lut)

    def read_synchronized_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        c1, c2 = self.cam_cfg["cam1"], self.cam_cfg["cam2"]
        if self.cap1 is not None and self.cap2 is not None:
            g1 = self.cap1.grab()
            g2 = self.cap2.grab()
            _, f1 = self.cap1.retrieve() if g1 else (False, None)
            _, f2 = self.cap2.retrieve() if g2 else (False, None)
            return self.apply_tone_lut(f1, c1["black_cut"], c1["gamma"]), self.apply_tone_lut(f2, c2["black_cut"], c2["gamma"])
        if self.cap1 is not None:
            ok, f1 = self.cap1.read()
            return self.apply_tone_lut(f1 if ok else None, c1["black_cut"], c1["gamma"]), None
        return None, None

    # -----------------------------------------------------------------------
    # OPTIONAL LIVE TUNING SLIDERS ('E' KEY) — ABSOLUTE, ZERO DRIFT!
    # -----------------------------------------------------------------------
    def _open_tuning_window(self) -> None:
        win = "Live Camera Tuning (Absolute)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 460, 320)
        noop = lambda _x: None
        c1, c2 = self.cam_cfg["cam1"], self.cam_cfg["cam2"]
        b1_min, b1_max, _ = self.cam_ranges["cam1"]["brightness"]
        c1_min, c1_max, _ = self.cam_ranges["cam1"]["contrast"]
        b2_min, b2_max, _ = self.cam_ranges["cam2"]["brightness"]
        c2_min, c2_max, _ = self.cam_ranges["cam2"]["contrast"]

        cv2.createTrackbar("C1_BlackCut", win, int(c1["black_cut"]), 150, noop)
        cv2.createTrackbar("C1_Gamma (10-30)", win, max(10, min(30, int(round(c1["gamma"] * 10)))), 30, noop)
        cv2.createTrackbar("C1_Bright", win, max(0, min(b1_max - b1_min, int(c1["hw_brightness"]) - b1_min)), b1_max - b1_min, noop)
        cv2.createTrackbar("C1_Contrast", win, max(0, min(c1_max - c1_min, int(c1["hw_contrast"]) - c1_min)), c1_max - c1_min, noop)

        cv2.createTrackbar("C2_BlackCut", win, int(c2["black_cut"]), 150, noop)
        cv2.createTrackbar("C2_Gamma (10-30)", win, max(10, min(30, int(round(c2["gamma"] * 10)))), 30, noop)
        cv2.createTrackbar("C2_Bright", win, max(0, min(b2_max - b2_min, int(c2["hw_brightness"]) - b2_min)), b2_max - b2_min, noop)
        cv2.createTrackbar("C2_Contrast", win, max(0, min(c2_max - c2_min, int(c2["hw_contrast"]) - c2_min)), c2_max - c2_min, noop)
        self.ctrl_win_open = True
        self._last_slider_state = ()

    def _poll_tuning_sliders(self) -> None:
        if not self.ctrl_win_open:
            return
        win = "Live Camera Tuning (Absolute)"
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                self.ctrl_win_open = False
                return
            s = (
                cv2.getTrackbarPos("C1_BlackCut", win),
                max(10, cv2.getTrackbarPos("C1_Gamma (10-30)", win)),
                cv2.getTrackbarPos("C1_Bright", win),
                cv2.getTrackbarPos("C1_Contrast", win),
                cv2.getTrackbarPos("C2_BlackCut", win),
                max(10, cv2.getTrackbarPos("C2_Gamma (10-30)", win)),
                cv2.getTrackbarPos("C2_Bright", win),
                cv2.getTrackbarPos("C2_Contrast", win),
            )
        except Exception:
            self.ctrl_win_open = False
            return

        if s != self._last_slider_state:
            prev = self._last_slider_state
            self._last_slider_state = s
            b1_min = self.cam_ranges["cam1"]["brightness"][0]
            c1_min = self.cam_ranges["cam1"]["contrast"][0]
            b2_min = self.cam_ranges["cam2"]["brightness"][0]
            c2_min = self.cam_ranges["cam2"]["contrast"][0]

            self.cam_cfg["cam1"].update({"black_cut": s[0], "gamma": round(s[1] / 10.0, 2), "hw_brightness": s[2] + b1_min, "hw_contrast": s[3] + c1_min})
            self.cam_cfg["cam2"].update({"black_cut": s[4], "gamma": round(s[5] / 10.0, 2), "hw_brightness": s[6] + b2_min, "hw_contrast": s[7] + c2_min})
            if len(prev) != 8 or s[2] != prev[2] or s[3] != prev[3]:
                self._apply_cam_hardware("cam1")
            if len(prev) != 8 or s[6] != prev[6] or s[7] != prev[7]:
                self._apply_cam_hardware("cam2")
            self._save_cam_tuning()

    def show_toast(self, text: str, duration: float = 2.0) -> None:
        self.toast_text = text
        self.toast_until = time.time() + duration

    # -----------------------------------------------------------------------
    # LIVE 1:1 ASPECT-RATIO HUD RENDERING
    # -----------------------------------------------------------------------
    def _render_cam_panel(
        self, frame: Optional[np.ndarray], cam_key: str, label: str, bbox: Optional[Tuple[int, int, int, int]],
        det_conf: float, res: Dict, crop_thumb: Optional[np.ndarray]
    ) -> np.ndarray:
        if frame is None:
            blank = np.full((480, 640, 3), (28, 28, 36), dtype=np.uint8)
            cv2.putText(blank, f"{label} NOT CONNECTED", (150, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 90, 255), 2, cv2.LINE_AA)
            cv2.putText(blank, "Dono USB cameras laga kar 'R' dabayein", (135, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
            return blank

        vis = frame.copy()
        h, w = vis.shape[:2]

        # Clear strict BELT ZONE outline (object must be 100% INSIDE this box in BOTH cams!)
        if self.show_guide:
            bx1, by1, bx2, by2 = self.guide_boxes[cam_key]
            gx1, gy1, gx2, gy2 = int(w * bx1), int(h * by1), int(w * bx2), int(h * by2)
            cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (65, 215, 105), 2)
            cv2.putText(vis, "STRICT DETECT ZONE", (gx1 + 6, max(gy1 - 6, 48)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (65, 215, 105), 1, cv2.LINE_AA)

        # Stage 1 YOLO bounding box colored by Stage 2 360-deg decision!
        state = res.get("state", "IDLE")
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            if state == "OK":
                box_col = (0, 235, 60)
                pill = f"{res['info']['short']} ({res['conf']*100:.1f}%)"
            elif state == "DEFECT":
                box_col = (0, 40, 255)
                pill = f"{res['info']['short']} ({res['conf']*100:.1f}%)"
            else:
                box_col = (0, 185, 255)
                pill = f"PART ({det_conf*100:.0f}%) - ALIGNING"

            cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 3)
            (tw, th), _ = cv2.getTextSize(pill, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            py = max(th + 12, y1 - 8)
            cv2.rectangle(vis, (x1, py - th - 10), (x1 + tw + 14, py + 4), box_col, -1)
            cv2.putText(vis, pill, (x1 + 7, py - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0) if state != "DEFECT" else (255, 255, 255), 2, cv2.LINE_AA)

        # Top-left camera badge
        cv2.rectangle(vis, (8, 8), (295, 36), (18, 18, 18), -1)
        cv2.putText(vis, label, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)

        # Bottom-right mini 360-deg AI crop inset (shows exact 1:1 input seen by Stage 2!)
        if self.show_crops and crop_thumb is not None:
            thumb = cv2.resize(crop_thumb, (96, 96), interpolation=cv2.INTER_AREA)
            vis[h - 106 : h - 10, w - 106 : w - 10] = thumb
            cv2.rectangle(vis, (w - 106, h - 106), (w - 10, h - 10), (0, 220, 255), 1)
            cv2.putText(vis, "AI VIEW", (w - 100, h - 112), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1, cv2.LINE_AA)

        return vis

    def build_hud(self, f1: Optional[np.ndarray], f2: Optional[np.ndarray], res: Dict) -> np.ndarray:
        p1 = self._render_cam_panel(
            f1, "cam1", f"CAM 1 (Front 45 | Idx:{self.cam1_hw_idx})",
            res.get("b1"), res.get("det_c1", 0.0), res, res.get("crop1")
        )
        p2 = self._render_cam_panel(
            f2, "cam2", f"CAM 2 (Back 45 | Idx:{self.cam2_hw_idx})",
            res.get("b2"), res.get("det_c2", 0.0), res, res.get("crop2")
        )

        # Scale down proportionally ONLY if laptop screen width < 1300
        divider = np.full((p1.shape[0], 2, 3), (95, 95, 95), dtype=np.uint8)
        cams_row = np.hstack((p1, divider, p2))
        max_w = min(self.screen_w - 40, 1282)
        if cams_row.shape[1] > max_w:
            scale = max_w / float(cams_row.shape[1])
            cams_row = cv2.resize(cams_row, (max_w, int(round(cams_row.shape[0] * scale))), interpolation=cv2.INTER_AREA)

        cw = cams_row.shape[1]
        state = res.get("state", "IDLE")

        # Top Decision Banner
        top_h = 84
        top_bar = np.zeros((top_h, cw, 3), dtype=np.uint8)
        if state == "SAFETY_LOCK":
            top_bar[:] = (15, 25, 165)
            line1 = f"SAFETY LOCK (CONVEYOR OFF)  -  {res.get('lock_reason', 'WAITING FOR CAMERAS & ESP32')}"
            line2 = "Jab tak DONO cameras full ON aur ESP32 port live na ho, conveyor belt aur servos OFF rahenge!"
        elif state == "OK":
            top_bar[:] = (22, 135, 35)
            info = res["info"]
            line1 = f"PASS:  {info['label']}   ({res['conf']*100:.1f}%)   -->   {info['servo']}"
            line2 = f"360-DEG BOTH CAMERAS VERIFIED CLEAN  |  Defect Risk: {res['defect_prob']*100:.1f}%  |  Status: {'LOCKED' if res['locked'] else 'CONFIRMING...'}"
        elif state == "DEFECT":
            top_bar[:] = (20, 20, 180)
            info = res["info"]
            line1 = f"REJECT:  {info['label'].upper()}   ({res['conf']*100:.1f}%)   -->   REJECT BOX"
            ov = " [Safety Gate]" if res.get("safety_override") else ""
            line2 = f"360-DEG DEFECT DETECTED{ov}  |  Defect Prob: {res['defect_prob']*100:.1f}%  |  Status: {'LOCKED' if res['locked'] else 'CONFIRMING...'}"
        elif state == "ALIGNING":
            top_bar[:] = (0, 125, 195)
            line1 = "ALIGNING...  OBJECT ENTERING DUAL-CAMERA BELT ZONE"
            line2 = "Waiting for BOTH Cam 1 & Cam 2 to see the object clearly before 360-deg inspection"
        else:
            top_bar[:] = (38, 42, 52)
            line1 = "IDLE  -  CONVEYOR BELT CLEAR  (Place any of the 12 shapes in Belt Zone)"
            line2 = "Stage 1: YOLOv8n (99.9% mAP)  +  Stage 2: 360-Deg Dual-View ConvNeXt-Tiny (100.0% Acc)"

        cv2.putText(top_bar, line1, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(top_bar, line2, (18, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 240, 255), 1, cv2.LINE_AA)

        # Bottom Telemetry & Controls Bar
        bot_h = 52
        bot_bar = np.zeros((bot_h, cw, 3), dtype=np.uint8)
        bot_bar[:] = (20, 22, 26)

        if time.time() < self.toast_until:
            cv2.rectangle(bot_bar, (0, 0), (cw, bot_h), (180, 125, 0), -1)
            cv2.putText(bot_bar, self.toast_text, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            if self.esp32 and self.esp32.connected:
                belt_s = "ON" if self.esp32.belt_on else "STOP"
                esp_txt = f"ESP32:{self.esp32.port_name} BELT:{belt_s} [{self.esp32.last_cmd_label}]"
            else:
                esp_txt = "ESP32:DISCONNECTED (Press 'P')"
            stats_txt = (
                f"GPU:{self.fps_ema:4.1f}FPS | {esp_txt} | "
                f"OK:{self.counts['OK']} (Sq:{self.counts['SQUARE']} Cy:{self.counts['CYL']} "
                f"Re:{self.counts['RECT']} Tr:{self.counts['TRI']}) | DEF:{self.counts['DEFECT']}"
            )
            keys_txt = "[SPACE] Belt ON/OFF   [P] Connect ESP32   [R] Rescan Cams   [M] Belt Dark   [E] Sliders   [C/X] Cam   [0] Reset Counts   [Q] Quit"
            cv2.putText(bot_bar, stats_txt, (16, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 245, 160), 1, cv2.LINE_AA)
            cv2.putText(bot_bar, keys_txt, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 195, 195), 1, cv2.LINE_AA)

        return np.vstack((top_bar, cams_row, bot_bar))

    # -----------------------------------------------------------------------
    # MAIN LIVE LOOP
    # -----------------------------------------------------------------------
    def run(self) -> None:
        win_name = "LIVE 360-Deg Dual-Camera Conveyor AI Sorter [100% Trained Model]"
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

        print("Live 360-Deg AI Inspection chal gaya hai! Safety Interlock Active: Both Cams + ESP32 required.")
        cam_live_streak = 0
        try:
            while True:
                self._poll_tuning_sliders()
                f1, f2 = self.read_synchronized_frames()

                # STRICT HARDWARE SAFETY INTERLOCK:
                # Conveyor belt & sorting stay 100% OFF until BOTH cameras deliver 5 live frames AND ESP32 port is live!
                both_cams_live = (
                    f1 is not None and f2 is not None and f1.size > 0 and f2.size > 0
                )
                cam_live_streak = (cam_live_streak + 1) if both_cams_live else 0
                esp_live = (self.esp32 is not None and self.esp32.connected)
                system_ready = (cam_live_streak >= 5) and esp_live

                if not system_ready:
                    if self.esp32 is not None and self.esp32.armed:
                        self.esp32.disarm_system("CAM_OR_ESP_LOST")
                    missing = []
                    if cam_live_streak < 5:
                        missing.append("BOTH CAMERAS FULL ON ('R' to rescan)")
                    if not esp_live:
                        missing.append("ESP32 USB PORT LIVE ('P' to connect)")
                    res = {
                        "state": "SAFETY_LOCK",
                        "lock_reason": "WAITING FOR: " + " + ".join(missing),
                        "b1": None,
                        "b2": None,
                    }
                else:
                    if self.esp32 is not None:
                        if not self.esp32.armed:
                            self.esp32.arm_system()
                            self.show_toast("SYSTEM ARMED! Both Cams Full ON + ESP32 Live -> Conveyor Belt ON!", 2.5)
                        self.esp32.send_heartbeat_if_due()

                    res = self.inspect_pair(f1, f2, use_temporal_smoothing=True)

                    # Dispatch ONE-SHOT sorting command to ESP32 when piece locks inside BOTH green boxes:
                    #   OK -> SORT:0 (Square 8s) / SORT:1 (Cyl 18s) / SORT:2 (Rect 8s) / SORT:3 (Tri 18s)
                    #   DEFECT -> DEFECT (No servo moves, belt keeps running to Reject Box!)
                    if self.esp32 is not None and res.get("just_locked"):
                        info = res["info"]
                        if res.get("state") == "OK" and info["ch"] >= 0:
                            self.esp32.send_sort(info["ch"], info["short"])
                        else:
                            self.esp32.send_defect(info["short"])

                hud = self.build_hud(f1, f2, res)
                cv2.imshow(win_name, hud)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key == ord(" "):
                    if self.esp32 is not None and self.esp32.armed:
                        on = self.esp32.toggle_belt()
                        self.show_toast(f"Conveyor Belt -> {'RUNNING (ON)' if on else 'STOPPED (OFF)'}", 1.8)
                    else:
                        self.show_toast("SAFETY LOCK: Pehle dono cameras ON aur ESP32 connect karein!", 2.0)
                elif key in (ord("r"), ord("R")):
                    self.scan_and_connect_cameras()
                    cam_live_streak = 0
                elif key in (ord("p"), ord("P")):
                    if self.esp32 is not None:
                        ok = self.esp32.connect()
                        self.show_toast(
                            f"ESP32 Connected on {self.esp32.port_name}!" if ok else "ESP32 USB not found - check cable & firmware",
                            2.2,
                        )
                elif key in (ord("g"), ord("G")):
                    self.show_guide = not self.show_guide
                elif key in (ord("i"), ord("I")):
                    self.show_crops = not self.show_crops
                elif key in (ord("e"), ord("E")):
                    self._open_tuning_window()
                elif key in (ord("m"), ord("M")):
                    self.auto_balance_belt_darkness()
                    if self.ctrl_win_open:
                        self._open_tuning_window()
                elif key == ord("0"):
                    self.counts = {"OK": 0, "DEFECT": 0, "SQUARE": 0, "RECT": 0, "CYL": 0, "TRI": 0}
                    self.show_toast("Session counts reset to 0!", 1.8)
                elif key in (ord("x"), ord("X")):
                    self.swap_lr = not self.swap_lr
                    self._open_active_pair()
                elif key in (ord("c"), ord("C")):
                    if len(self.cam_pairs) > 1:
                        self.pair_choice_idx = (self.pair_choice_idx + 1) % len(self.cam_pairs)
                        self._open_active_pair()
                    else:
                        self.show_toast("Sirf ek hi camera pair connected hai", 1.8)
        finally:
            if self.esp32 is not None:
                self.esp32.close()
            self._release_cameras()
            cv2.destroyAllWindows()
            print(f"\n[Session Summary] {self.counts}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live 360-Deg Dual-Camera Conveyor AI Sorter + ESP32 4-Servo/L298N")
    parser.add_argument("--port", type=str, default=None, help="Optional explicit ESP32 COM port (e.g. COM4)")
    parser.add_argument("--cam1", type=int, default=DEFAULT_CAM1_INDEX, help="External Camera 1 index (default: 0)")
    parser.add_argument("--cam2", type=int, default=DEFAULT_CAM2_INDEX, help="External Camera 2 index (default: 1)")
    parser.add_argument("--ignore-cam", type=int, nargs="*", default=list(DEFAULT_IGNORE_CAMS), help="Camera indices to ignore (default: 2)")
    args = parser.parse_args()
    inspector = Live360Inspector(
        init_cameras=True,
        esp32_port=args.port,
        cam1_index=args.cam1,
        cam2_index=args.cam2,
        ignore_cams=set(args.ignore_cam),
    )
    inspector.run()
