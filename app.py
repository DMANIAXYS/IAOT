import os
import ssl
import hmac
import hashlib
import json
import time
import random
import tempfile
import threading
from datetime import datetime
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
from PIL import Image, ImageDraw
import streamlit as st

try:
    import cv2
    CV2_VIDEO_AVAILABLE = hasattr(cv2, "VideoCapture")
except Exception:
    cv2 = None
    CV2_VIDEO_AVAILABLE = False

try:
    import torch
    torch.classes.__path__ = []
except Exception:
    pass

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = CV2_VIDEO_AVAILABLE
except Exception:
    YOLO_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "library_ai_weights.json")
FORECAST_MODEL_PATH = os.path.join(BASE_DIR, "library_forecast_weights.json")
DEFAULT_VIDEO_PATH = os.path.join(BASE_DIR, "library_footage.mp4")
WOKWI_PROJECT_URL = "https://wokwi.com/projects/480876817709932545"

# Cryptographic & MQTTS Broker Configuration
SECRET_KEY      = b"AIOT_LIB_2026_SEC_KEY"
BROKER          = "broker.emqx.io"
PORT            = 8883
TOPIC_TELEMETRY = "library/younes_aiot_2026/telemetry"
TOPIC_CONTROL   = "library/younes_aiot_2026/control"

# Academic Schedule Constants
CLOSED_DAYS = {4, 5}             # Friday and Saturday closed
OPEN_HOURS  = list(range(8, 20)) # 08:00 to 19:00
EXAM_MONTHS = {12, 1, 5, 6}      # End-of-semester revision and exam months
DAY_NAMES   = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Fault Debounce and Vision Audit Intervals
DEBOUNCE_STRIKES_REQUIRED = 2
ALERT_HOLD_SECONDS        = 4.0
YOLO_AUDIT_INTERVAL_SEC   = 10.0

st.set_page_config(page_title="Smart Library", layout="wide")

# Clean Light / Slate-Navy Styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .brand-header {
            display: flex;
            align-items: center;
            gap: 14px;
            padding: 2px 0 12px 0;
            margin-bottom: 6px;
        }
        .brand-mark {
            width: 44px;
            height: 44px;
            border-radius: 10px;
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.22);
            flex-shrink: 0;
        }
        .brand-title {
            font-size: 2.25rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.1;
            background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .brand-underline {
            width: 52px;
            height: 3.5px;
            background: linear-gradient(90deg, #1E3A8A, #2563EB);
            border-radius: 2px;
            margin-top: 6px;
        }
        .privacy-box {
            background-color: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0F766E;
            border-radius: 6px;
            padding: 12px 16px;
            font-size: 0.88rem;
            color: #1E293B;
            margin-top: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_ai_models():
    """Loads pre-trained NumPy weights for fault classification and occupancy forecasting."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Missing model file: {MODEL_PATH}. Run train_model.py first.")
        st.stop()
    if not os.path.exists(FORECAST_MODEL_PATH):
        st.error(f"Missing model file: {FORECAST_MODEL_PATH}. Run train_forecast.py first.")
        st.stop()

    with open(MODEL_PATH, "r", encoding="utf-8") as f:
        raw_fault = json.load(f)
    fault_w = {
        k: np.array(v, dtype=np.float64)
        for k, v in raw_fault.items()
        if k != "feature_importance"
    }
    fi = raw_fault.get("feature_importance", [0.33, 0.33, 0.33])

    with open(FORECAST_MODEL_PATH, "r", encoding="utf-8") as f:
        raw_fc = json.load(f)
    forecast_w = {k: np.array(v, dtype=np.float64) for k, v in raw_fc.items()}

    return fault_w, fi, forecast_w


@st.cache_resource
def load_vision_detector():
    """Loads lightweight YOLO nano detector configured for single-CPU cloud containers."""
    if not YOLO_AVAILABLE:
        return None
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    for model_name in ["yolov8n.pt", "yolo11n.pt"]:
        try:
            return YOLO(model_name)
        except Exception as e:
            print(f"[YOLO LOAD ERROR] {model_name}: {e}")
            continue
    return None


ai_weights, feature_importance, forecast_weights = load_ai_models()
vision_model = load_vision_detector()

CLASS_INFO = {
    0: ("NOMINAL", False, 0, "All four sensors (Door A, Door B, CO2, Noise) agree within tolerance."),
    1: ("DOOR FAULT", True, 1, "Doorway counter anomaly or A/B pair mismatch — CCTV verification active."),
    2: ("CO2 CORRUPTED", True, 2, "CO2 sensor (GPIO 34) anomaly confirmed — CCTV verification active."),
    3: ("NOISE CORRUPTED", True, 3, "Acoustic sensor (GPIO 35) anomaly confirmed — CCTV verification active."),
    4: ("MULTI-FAULT", True, 4, "Multiple sensor conflict confirmed — CCTV verification active."),
}


class SharedTelemetryStore:
    """Thread-safe state container shared between the MQTTS listener and Streamlit UI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.door_count = 0
        self.entries_today = 0
        self.triggers_a = 0
        self.triggers_b = 0
        self.co2_raw = 0
        self.noise_raw = 0

        self.status = "NOMINAL"
        self.anomaly = False
        self.pred_class = 0
        self.reason = CLASS_INFO[0][3]
        self.confidence = 100.0
        self.class_probs = [1.0, 0.0, 0.0, 0.0, 0.0]

        self.consecutive_anomalies = 0
        self.alert_hold_until = 0.0
        self.verifying_transient = False

        self.last_updated = time.time()
        self.last_mqtt_rx = 0.0
        self.last_seq = 0
        self.last_sent_anomaly = None
        self.history = []
        self.security_logs = []
        self.verified_count = 0
        self.blocked_count = 0
        self.total_seats = 150
        self.env_override = False
        self.sim_co2_raw = 467
        self.sim_noise_raw = 598


@st.cache_resource
def get_telemetry_store() -> SharedTelemetryStore:
    return SharedTelemetryStore()


store = get_telemetry_store()


class BackgroundVisionWorker:
    """Executes event-triggered CCTV verification asynchronously every 10 seconds in RAM."""

    def __init__(self, telemetry_store: SharedTelemetryStore):
        self.store = telemetry_store
        self.lock = threading.Lock()
        self.wake_event = threading.Event()

        self.video_path = DEFAULT_VIDEO_PATH
        self.conf_thresh = 0.25
        self._applied_params = None

        self.cached_audit = None
        self.last_cam_count = None
        self.audit_cycle = 0
        self.last_check_time = 0.0
        self.sampled_ms = None
        self.force_new_frame = False
        self.is_scanning = False
        self.last_error = None

        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def update_config(self, video_path: str, conf_thresh: float):
        new_params = (video_path, conf_thresh)
        with self.lock:
            changed = self._applied_params is not None and self._applied_params != new_params
            self.video_path = video_path
            self.conf_thresh = conf_thresh
        if changed:
            self.wake_event.set()

    def trigger_immediate_scan(self, new_frame: bool = True):
        with self.lock:
            if new_frame:
                self.force_new_frame = True
                self.sampled_ms = None
        self.wake_event.set()

    def reset_audit(self):
        with self.lock:
            self.cached_audit = None
            self.last_cam_count = None
            self.audit_cycle = 0
            self.last_check_time = 0.0
            self.sampled_ms = None
            self.force_new_frame = False
            self.is_scanning = False
            self.last_error = None

    def get_snapshot(self):
        with self.lock:
            next_sec = max(0, int(round(YOLO_AUDIT_INTERVAL_SEC - (time.time() - self.last_check_time))))
            return {
                "audit_res": self.cached_audit,
                "last_cam_count": self.last_cam_count,
                "audit_cycle": self.audit_cycle,
                "next_yolo_sec": next_sec,
                "is_scanning": self.is_scanning,
                "last_error": self.last_error,
            }

    def _extract_and_detect(self, video_path: str, conf_thresh: float, keep_same_frame: bool):
        if vision_model is None or not CV2_VIDEO_AVAILABLE:
            self.last_error = "Vision model or OpenCV unavailable."
            return None
        if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
            self.last_error = "Upload an .mp4 footage file in the sidebar to run CCTV audit."
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.last_error = "OpenCV failed to decode the video file."
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        duration_sec = min(30.0, total_frames / fps) if total_frames > 0 else 10.0

        with self.lock:
            if (
                not keep_same_frame
                or self.sampled_ms is None
                or self.sampled_ms > duration_sec * 1000.0
            ):
                self.sampled_ms = round(random.uniform(0.2, max(0.5, duration_sec - 0.2)) * 1000.0, 1)
                self.audit_cycle += 1
            target_ms = self.sampled_ms

        cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
        ret, frame_bgr = cap.read()

        if not ret or frame_bgr is None:
            target_frame = min(max(0, total_frames - 1), int((target_ms / 1000.0) * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame_bgr = cap.read()

        cap.release()
        if not ret or frame_bgr is None:
            self.last_error = "Could not extract video frame."
            return None

        # Resize wide HD frames to 640px for fast, low-RAM cloud CPU inference
        h, w = frame_bgr.shape[:2]
        if w > 640:
            scale = 640.0 / w
            frame_bgr = cv2.resize(frame_bgr, (640, int(h * scale)))

        # Class 0 restricts detection strictly to anonymous person bounding boxes
        results = vision_model.predict(
            frame_bgr,
            classes=[0],
            conf=0.10,
            iou=0.45,
            imgsz=640,
            verbose=False,
        )

        rgb_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(rgb_img)

        detections = []
        for box in results[0].boxes:
            conf = float(box.conf[0])
            if conf >= conf_thresh:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append((x1, y1, x2, y2, conf))

        detections.sort(key=lambda b: b[0])

        line_w = max(2, int(rgb_img.width / 320))
        for idx, (x1, y1, x2, y2, conf) in enumerate(detections, start=1):
            draw.rectangle([x1, y1, x2, y2], outline=(16, 185, 129), width=line_w)
            label = f"Subject #{idx} ({conf:.2f})"
            draw.rectangle([x1, max(0, y1 - 20), x1 + len(label) * 7 + 8, y1], fill=(16, 185, 129))
            draw.text((x1 + 4, max(2, y1 - 17)), label, fill=(255, 255, 255))

        self.last_error = None
        ts_sec = round(target_ms / 1000.0, 2)
        return {
            "image": rgb_img,
            "person_count": len(detections),
            "frame_idx": int(ts_sec * fps),
            "timestamp_sec": ts_sec,
            "duration_sec": round(duration_sec, 1),
        }

    def _run_loop(self):
        while True:
            self.wake_event.wait(timeout=0.5)
            self.wake_event.clear()

            with self.store.lock:
                anomaly_active = self.store.anomaly

            if not anomaly_active:
                with self.lock:
                    if self.cached_audit is not None or self.audit_cycle > 0:
                        self.cached_audit = None
                        self.last_cam_count = None
                        self.audit_cycle = 0
                        self.last_check_time = 0.0
                        self.sampled_ms = None
                        self.last_error = None
                continue

            with self.lock:
                v_path = self.video_path
                c_thresh = self.conf_thresh
                cur_params = (v_path, c_thresh)
                params_changed = self._applied_params is not None and self._applied_params != cur_params
                need_full_scan = (
                    self.cached_audit is None
                    or self.force_new_frame
                    or (time.time() - self.last_check_time) >= YOLO_AUDIT_INTERVAL_SEC
                )

            if not need_full_scan and not params_changed:
                continue

            with self.lock:
                self.is_scanning = True
                if need_full_scan:
                    self.force_new_frame = False

            res = None
            try:
                res = self._extract_and_detect(
                    v_path,
                    c_thresh,
                    keep_same_frame=(params_changed and not need_full_scan),
                )
            except Exception as e:
                print(f"[VISION WORKER ERROR] {e}")
                with self.lock:
                    self.last_error = str(e)
            finally:
                with self.lock:
                    self.is_scanning = False
                    self._applied_params = cur_params
                    if res is not None:
                        self.cached_audit = res
                        self.last_cam_count = res["person_count"]
                        if need_full_scan:
                            self.last_check_time = time.time()
                    else:
                        self.last_check_time = time.time() - (YOLO_AUDIT_INTERVAL_SEC - 4.0)


@st.cache_resource
def get_vision_worker() -> BackgroundVisionWorker:
    return BackgroundVisionWorker(store)


vision_worker = get_vision_worker()

defaults = {
    "door_count": 0,
    "entries_today": 0,
    "triggers_a": 0,
    "triggers_b": 0,
    "co2_raw": 0,
    "noise_raw": 0,
    "status": "NOMINAL",
    "anomaly": False,
    "verifying_transient": False,
    "pred_class": 0,
    "reason": CLASS_INFO[0][3],
    "confidence": 100.0,
    "class_probs": [1.0, 0.0, 0.0, 0.0, 0.0],
    "last_updated": time.time(),
    "history": [],
    "security_logs": [],
    "verified_count": 0,
    "blocked_count": 0,
    "total_seats": 150,
    "blind_spot_pct": 15,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def sync_store_to_session():
    with store.lock:
        st.session_state.door_count = store.door_count
        st.session_state.entries_today = store.entries_today
        st.session_state.triggers_a = store.triggers_a
        st.session_state.triggers_b = store.triggers_b
        st.session_state.co2_raw = store.co2_raw
        st.session_state.noise_raw = store.noise_raw
        st.session_state.status = store.status
        st.session_state.anomaly = store.anomaly
        st.session_state.verifying_transient = store.verifying_transient
        st.session_state.pred_class = store.pred_class
        st.session_state.reason = store.reason
        st.session_state.confidence = store.confidence
        st.session_state.class_probs = list(store.class_probs)
        st.session_state.last_updated = store.last_updated
        st.session_state.history = list(store.history)
        st.session_state.security_logs = list(store.security_logs)
        st.session_state.verified_count = store.verified_count
        st.session_state.blocked_count = store.blocked_count


def is_esp32_online() -> bool:
    with store.lock:
        return (time.time() - store.last_mqtt_rx) < 12.0


def compute_hmac(canonical_msg: str) -> str:
    return hmac.new(SECRET_KEY, canonical_msg.encode("utf-8"), hashlib.sha256).hexdigest()


def log_security_event_threadsafe(level: str, event: str, details: str):
    store.security_logs.insert(
        0,
        {
            "Time": time.strftime("%H:%M:%S"),
            "Status": level,
            "Event": event,
            "Details": details,
        },
    )
    store.security_logs = store.security_logs[:30]


def send_signed_command(client, command: str = "none", ai_anomaly: int = -1):
    ts = int(time.time())
    canonical = f"{command}|{ai_anomaly}|{ts}"
    sig = compute_hmac(canonical)
    payload = json.dumps(
        {"command": command, "ai_anomaly": ai_anomaly, "ts": ts, "hmac": sig}
    )
    client.publish(TOPIC_CONTROL, payload)


def predict_hourly_occupancy(month: int, weekday: int, hour: int) -> float:
    """Runs forward inference on the temporal occupancy forecasting MLP."""
    if weekday in CLOSED_DAYS or hour < 8 or hour > 19:
        return 0.0

    is_exam = 1.0 if month in EXAM_MONTHS else 0.0
    h_norm = (hour - 8.0) / 11.0
    h_angle = 2.0 * np.pi * h_norm
    m_angle = 2.0 * np.pi * ((month - 1.0) / 12.0)

    x = np.array(
        [[
            h_norm, np.sin(h_angle), np.cos(h_angle),
            weekday / 6.0, 0.0,
            np.sin(m_angle), np.cos(m_angle), is_exam,
        ]],
        dtype=np.float64,
    )
    a1 = np.maximum(0, x @ forecast_weights["W1"] + forecast_weights["b1"])
    a2 = np.maximum(0, a1 @ forecast_weights["W2"] + forecast_weights["b2"])
    z3 = a2 @ forecast_weights["W3"] + forecast_weights["b3"]
    pred = float(1.0 / (1.0 + np.exp(-np.clip(z3[0, 0], -20.0, 20.0))))
    return float(np.clip(pred, 0.0, 1.0))


def compensate_cctv_blind_spots(cam_count: int, total_seats: int, blind_spot_pct: int) -> int:
    """Adjusts visible CCTV count for blind-spot occlusion while keeping zero frames strictly at 0."""
    if cam_count <= 0:
        return 0
    keep_ratio = max(0.50, 1.0 - (blind_spot_pct / 100.0))
    compensated = int(round(cam_count / keep_ratio))
    return min(int(total_seats), compensated)


def evaluate_with_ml(
    door_count: int,
    entries_today: int,
    triggers_a: int,
    triggers_b: int,
    co2_raw: int,
    noise_raw: int,
    total_seats: int,
):
    """Combines 5-class MLP inference with dual-door pair and physical consistency checks."""
    cap = max(60, int(total_seats))
    occ_ratio = min(1.25, door_count / float(cap))

    x = np.array([[occ_ratio, co2_raw / 4095.0, noise_raw / 4095.0]], dtype=np.float64)
    a1 = np.maximum(0, x @ ai_weights["W1"] + ai_weights["b1"])
    a2 = np.maximum(0, a1 @ ai_weights["W2"] + ai_weights["b2"])
    z3 = a2 @ ai_weights["W3"] + ai_weights["b3"]
    exp_z = np.exp(z3 - np.max(z3, axis=1, keepdims=True))
    probs = (exp_z / np.sum(exp_z, axis=1, keepdims=True))[0].tolist()

    pred = int(np.argmax(probs))
    confidence = float(probs[pred] * 100.0)

    pair_diff = abs(triggers_a - triggers_b)
    if pair_diff > 2:
        pred = 1
        confidence = max(confidence, 96.5)

    est_occ_co2 = max(0.0, (co2_raw - 350.0) / 3500.0)
    est_occ_noise = max(0.0, (noise_raw - 280.0) / 3400.0)
    ratio_thresh = 0.12

    if pred == 0:
        if abs(occ_ratio - est_occ_co2) >= ratio_thresh and abs(occ_ratio - est_occ_noise) >= ratio_thresh:
            pred = 1
            confidence = max(confidence, 93.0)
        elif abs(est_occ_co2 - occ_ratio) >= ratio_thresh and abs(est_occ_co2 - est_occ_noise) >= ratio_thresh:
            pred = 2
            confidence = max(confidence, 93.0)
        elif abs(est_occ_noise - occ_ratio) >= ratio_thresh and abs(est_occ_noise - est_occ_co2) >= ratio_thresh:
            pred = 3
            confidence = max(confidence, 93.0)

    status, anomaly, pred_class, reason = CLASS_INFO[pred]
    if pair_diff > 2:
        reason = (
            f"Dual-door trigger mismatch (Outer A={triggers_a} vs Inner B={triggers_b}) — "
            "CCTV tie-breaker isolating degraded sensor."
        )
    return status, anomaly, pred_class, reason, confidence, probs


def apply_local_fallback_command(command: str):
    """Emulates ESP32 hardware response locally when Wokwi simulator is offline."""
    wake_vision = False
    reset_vision = False
    with store.lock:
        if (time.time() - store.last_mqtt_rx) < 12.0:
            return
        cap = max(60, int(store.total_seats))
        if command == "increment":
            store.door_count += 1
            store.entries_today += 1
            store.triggers_a += 1
            store.triggers_b += 1
            ratio = min(1.0, store.door_count / float(cap))
            store.co2_raw = int(350 + ratio * 3500)
            store.noise_raw = int(280 + ratio * 3400)
        elif command == "decrement":
            if store.door_count > 0:
                store.door_count -= 1
                store.triggers_a += 1
                store.triggers_b += 1
            ratio = min(1.0, store.door_count / float(cap))
            store.co2_raw = int(350 + ratio * 3500)
            store.noise_raw = int(280 + ratio * 3400)
        elif command == "fault_a":
            store.triggers_a += 5
        elif command == "fault_b":
            store.triggers_b += 5
        elif command == "reset":
            store.door_count = 0
            store.entries_today = 0
            store.triggers_a = 0
            store.triggers_b = 0
            store.co2_raw = 350
            store.noise_raw = 280
            store.consecutive_anomalies = 0
            store.alert_hold_until = 0.0
            store.env_override = False

        prev_anomaly = store.anomaly
        active_co2 = store.sim_co2_raw if store.env_override else store.co2_raw
        active_noise = store.sim_noise_raw if store.env_override else store.noise_raw
        status, anomaly, pred_class, reason, conf, probs = evaluate_with_ml(
            store.door_count,
            store.entries_today,
            store.triggers_a,
            store.triggers_b,
            active_co2,
            active_noise,
            store.total_seats,
        )
        store.status = status
        store.anomaly = anomaly
        store.pred_class = pred_class
        store.reason = reason
        store.confidence = conf
        store.class_probs = probs
        store.last_updated = time.time()

        store.history.append(
            {
                "Time": time.strftime("%H:%M:%S"),
                "Door Count": store.door_count,
                "Entries Today": store.entries_today,
                "CO2 Raw": active_co2,
                "Noise Raw": active_noise,
                "State": store.status,
                "AI Confidence (%)": round(store.confidence, 1),
            }
        )
        store.history = store.history[-150:]

        if store.anomaly and not prev_anomaly:
            wake_vision = True
        elif not store.anomaly and prev_anomaly:
            reset_vision = True

    if wake_vision:
        vision_worker.trigger_immediate_scan(new_frame=True)
    elif reset_vision:
        vision_worker.reset_audit()


def style_sensor_table(row: pd.Series):
    """Applies semantic row colors to distinguish healthy, degraded, and failed sensors."""
    status = str(row["Status"])
    if "REPLACEMENT" in status:
        return ["background-color: #FEE2E2; color: #7F1D1D"] * len(row)
    if status != "HEALTHY":
        return ["background-color: #FEF3C7; color: #78350F"] * len(row)
    return ["background-color: #DCFCE7; color: #14532D"] * len(row)


def diagnose_all_four_sensors(
    door_count: int,
    entries_today: int,
    triggers_a: int,
    triggers_b: int,
    co2_raw: int,
    noise_raw: int,
    cam_count: int,
    pred_class: int,
    total_seats: int,
    blind_spot_pct: int,
):
    """Reconciles all four sensors against asymmetric CCTV margins to isolate hardware faults."""
    cap = max(60, int(total_seats))
    pair_diff = abs(triggers_a - triggers_b)
    pair_mismatch = pair_diff > 2

    allowed_upper_excess = max(1, int(round(0.03 * cam_count)))
    allowed_lower_blindspot = max(2, int(round((blind_spot_pct / 100.0) * max(door_count, cam_count))))

    cctv_compensated_occ = compensate_cctv_blind_spots(cam_count, cap, blind_spot_pct)

    door_undercount = (cam_count - door_count) > allowed_upper_excess
    door_ghostcount = (door_count - cam_count) > allowed_lower_blindspot

    if door_undercount or door_ghostcount or pair_mismatch:
        ref_occ = float(cctv_compensated_occ)
    else:
        ref_occ = float(max(door_count, cctv_compensated_occ))

    ref_ratio = min(1.0, ref_occ / float(cap))
    exp_co2 = int(np.clip(350 + ref_ratio * 3500, 0, 4095))
    exp_noise = int(np.clip(280 + ref_ratio * 3400, 0, 4095))

    err_co2_ratio = abs(co2_raw - exp_co2) / 3500.0
    err_noise_ratio = abs(noise_raw - exp_noise) / 3400.0

    a_faulty = False
    b_faulty = False
    a_action, b_action = "HEALTHY", "HEALTHY"
    a_remark = f"Synchronized with Inner B ({triggers_a} triggers; tolerance +/-2)."
    b_remark = f"Synchronized with Outer A ({triggers_b} triggers; tolerance +/-2)."

    if pair_mismatch:
        min_expected_triggers = max(entries_today, cctv_compensated_occ)
        if triggers_a < triggers_b:
            if triggers_b <= max(min_expected_triggers * 2 + 2, 4) and triggers_a < min_expected_triggers:
                a_faulty = True
                a_action = "REPLACEMENT REQUIRED" if triggers_a == 0 else "INSPECT & REALIGN"
                a_remark = (
                    f"Missing triggers (A={triggers_a} vs B={triggers_b}; CCTV confirms ~{cctv_compensated_occ} inside). "
                    "Outer HC-SR04 (GPIO 18/5) is obstructed or unresponsive."
                )
            else:
                b_faulty = True
                b_action = "INSPECT / REPLACE"
                b_remark = (
                    f"Spurious triggers (B={triggers_b} vs A={triggers_a}; CCTV confirms ~{cctv_compensated_occ} inside). "
                    "Inner HC-SR04 (GPIO 19/21) exhibits echo interference."
                )
        else:
            if triggers_a <= max(min_expected_triggers * 2 + 2, 4) and triggers_b < min_expected_triggers:
                b_faulty = True
                b_action = "REPLACEMENT REQUIRED" if triggers_b == 0 else "INSPECT & REALIGN"
                b_remark = (
                    f"Missing triggers (B={triggers_b} vs A={triggers_a}; CCTV confirms ~{cctv_compensated_occ} inside). "
                    "Inner HC-SR04 (GPIO 19/21) is obstructed or unresponsive."
                )
            else:
                a_faulty = True
                a_action = "INSPECT / REPLACE"
                a_remark = (
                    f"Spurious triggers (A={triggers_a} vs B={triggers_b}; CCTV confirms ~{cctv_compensated_occ} inside). "
                    "Outer HC-SR04 (GPIO 18/5) exhibits echo interference."
                )
    elif door_undercount:
        a_faulty = True
        b_faulty = True
        a_action = "CHECK BEAM COVERAGE"
        b_action = "CHECK BEAM COVERAGE"
        shared_msg = (
            f"Correlated undercount: Door={door_count} vs CCTV={cam_count} visible (~{cctv_compensated_occ} est., "
            f"max upper deficit +{allowed_upper_excess}). Indicates simultaneous side-by-side entry."
        )
        a_remark = shared_msg
        b_remark = shared_msg
    elif door_ghostcount:
        a_faulty = True
        b_faulty = True
        a_action = "RECALIBRATE PAIR"
        b_action = "RECALIBRATE PAIR"
        shared_msg = (
            f"Elevated door count ({door_count} vs {cam_count} visible in CCTV; exceeds {blind_spot_pct}% "
            f"blind-spot margin of -{allowed_lower_blindspot} seats)."
        )
        a_remark = shared_msg
        b_remark = shared_msg

    co2_faulty = err_co2_ratio >= 0.14 or pred_class == 2
    if co2_faulty:
        if co2_raw <= 80 or co2_raw >= 4000:
            co2_action = "REPLACEMENT REQUIRED"
            co2_remark = (
                f"ADC rail saturation/dropout (raw={co2_raw}, expected ~{exp_co2}). "
                "Open circuit or shorted line on GPIO 34 — replace CO2 module."
            )
        elif co2_raw < exp_co2:
            co2_action = "INSPECT & RECALIBRATE"
            co2_remark = (
                f"Below-baseline CO2 reading ({co2_raw} vs ~{exp_co2} for ~{int(round(ref_occ))} occupants). "
                "Verify 3.3V/GND continuity on GPIO 34 and run baseline calibration."
            )
        else:
            co2_action = "INSPECT & RECALIBRATE"
            co2_remark = (
                f"Above-baseline CO2 drift ({co2_raw} vs ~{exp_co2} for ~{int(round(ref_occ))} occupants). "
                "Check Analog Pin 34 for voltage offset or sensor drift."
            )
    else:
        co2_action = "HEALTHY"
        co2_remark = f"Within tolerance ({co2_raw} vs ~{exp_co2} expected)."

    noise_faulty = err_noise_ratio >= 0.14 or pred_class == 3
    if noise_faulty:
        if noise_raw <= 80 or noise_raw >= 4000:
            noise_action = "REPLACEMENT REQUIRED"
            noise_remark = (
                f"ADC rail saturation/dropout (raw={noise_raw}, expected ~{exp_noise}). "
                "Faulty transducer or shorted line on GPIO 35 — replace acoustic module."
            )
        elif noise_raw < exp_noise:
            noise_action = "INSPECT / REPLACE MIC"
            noise_remark = (
                f"Attenuated acoustic reading ({noise_raw} vs ~{exp_noise} for ~{int(round(ref_occ))} occupants). "
                "Verify GPIO 35 signal path and preamp gain."
            )
        else:
            noise_action = "INSPECT / REPLACE MIC"
            noise_remark = (
                f"Elevated acoustic spike ({noise_raw} vs ~{exp_noise} for ~{int(round(ref_occ))} occupants). "
                "Check Analog Pin 35 ground reference for electrical interference."
            )
    else:
        noise_action = "HEALTHY"
        noise_remark = f"Within tolerance ({noise_raw} vs ~{exp_noise} expected)."

    sensors = [
        {
            "Sensor": "Outer Door Sensor A (HC-SR04)",
            "Pin": "GPIO 18 / 5",
            "Actual": f"{triggers_a} trig (Occ: {door_count})",
            "Expected": f"{triggers_b} trig | CCTV: {cam_count} (-{allowed_lower_blindspot}/+{allowed_upper_excess})",
            "faulty": a_faulty,
            "priority": 1 if (a_faulty and not b_faulty) else 0,
            "error_norm": round(max(pair_diff / 10.0, abs(door_count - cam_count) / float(cap)), 3),
            "Action": a_action,
            "Remark": a_remark,
        },
        {
            "Sensor": "Inner Door Sensor B (HC-SR04)",
            "Pin": "GPIO 19 / 21",
            "Actual": f"{triggers_b} trig (Occ: {door_count})",
            "Expected": f"{triggers_a} trig | CCTV: {cam_count} (-{allowed_lower_blindspot}/+{allowed_upper_excess})",
            "faulty": b_faulty,
            "priority": 1 if (b_faulty and not a_faulty) else 0,
            "error_norm": round(max(pair_diff / 10.0, abs(door_count - cam_count) / float(cap)), 3),
            "Action": b_action,
            "Remark": b_remark,
        },
        {
            "Sensor": "CO2 Air Quality Sensor",
            "Pin": "Analog GPIO 34",
            "Actual": f"{co2_raw}",
            "Expected": f"~{exp_co2}",
            "faulty": co2_faulty,
            "priority": 1 if pred_class == 2 else 0,
            "error_norm": round(err_co2_ratio, 3),
            "Action": co2_action,
            "Remark": co2_remark,
        },
        {
            "Sensor": "Ambient Acoustic Sensor",
            "Pin": "Analog GPIO 35",
            "Actual": f"{noise_raw}",
            "Expected": f"~{exp_noise}",
            "faulty": noise_faulty,
            "priority": 1 if pred_class == 3 else 0,
            "error_norm": round(err_noise_ratio, 3),
            "Action": noise_action,
            "Remark": noise_remark,
        },
    ]

    sensors.sort(key=lambda s: (s["priority"], s["faulty"], s["error_norm"]), reverse=True)
    faulty_sensors = [s for s in sensors if s["faulty"]]
    return faulty_sensors, sensors, cctv_compensated_occ


def on_message(client, userdata, msg):
    """Validates incoming MQTTS packets (schema, bounds, HMAC, sequence) and runs debounced inference."""
    wake_vision = False
    reset_vision = False

    try:
        raw_text = msg.payload.decode("utf-8")
        payload = json.loads(raw_text)

        dc = payload.get("door_count")
        entries = payload.get("entries_today", dc)
        trig_a = payload.get("triggers_a", dc)
        trig_b = payload.get("triggers_b", dc)
        co2 = payload.get("co2_raw")
        noise = payload.get("noise_raw")
        seq = payload.get("seq", 0)
        recv_hmac = payload.get("hmac", "")

        with store.lock:
            if not all(isinstance(v, int) for v in [dc, entries, trig_a, trig_b, co2, noise]):
                store.blocked_count += 1
                log_security_event_threadsafe("BLOCKED", "Malformed Schema", "Non-integer telemetry fields dropped")
                return

            if not (0 <= dc <= 1000 and 0 <= entries <= 10000 and 0 <= co2 <= 4095 and 0 <= noise <= 4095):
                store.blocked_count += 1
                log_security_event_threadsafe(
                    "BLOCKED", "Range Violation", f"Out-of-bounds payload rejected (dc={dc}, co2={co2})"
                )
                return

            canonical = f"{dc}|{entries}|{trig_a}|{trig_b}|{co2}|{noise}|{seq}"
            expected_hmac = compute_hmac(canonical)
            if not hmac.compare_digest(expected_hmac, str(recv_hmac).lower()):
                store.blocked_count += 1
                log_security_event_threadsafe(
                    "BLOCKED",
                    "HMAC Verification Failed",
                    f"Forged or tampered signature on seq={seq} (dc={dc}, co2={co2}, noise={noise})",
                )
                return

            if seq != 0 and seq == store.last_seq:
                store.blocked_count += 1
                log_security_event_threadsafe("BLOCKED", "Replay Rejected", f"Duplicate sequence number #{seq}")
                return

            now_ts = time.time()
            store.last_seq = seq
            store.last_mqtt_rx = now_ts
            store.verified_count += 1
            if store.verified_count == 1 or store.verified_count % 25 == 0:
                log_security_event_threadsafe("VERIFIED", "Authenticated Packet", f"TLS + HMAC-SHA256 valid (seq #{seq})")

            prev_anomaly = store.anomaly

            if not store.env_override:
                raw_status, raw_anomaly, raw_pred_class, raw_reason, raw_conf, raw_probs = evaluate_with_ml(
                    dc, entries, trig_a, trig_b, co2, noise, store.total_seats
                )

                # 2-strike persistence filter + 4-second alert hold against transient spikes
                if raw_anomaly:
                    store.consecutive_anomalies += 1
                    if store.consecutive_anomalies >= DEBOUNCE_STRIKES_REQUIRED or store.anomaly:
                        store.anomaly = True
                        store.verifying_transient = False
                        store.alert_hold_until = now_ts + ALERT_HOLD_SECONDS
                        store.status = raw_status
                        store.pred_class = raw_pred_class
                        store.reason = raw_reason
                        store.confidence = raw_conf
                        store.class_probs = raw_probs
                    else:
                        store.verifying_transient = True
                else:
                    store.consecutive_anomalies = 0
                    store.verifying_transient = False
                    if store.anomaly and now_ts < store.alert_hold_until:
                        pass
                    else:
                        store.anomaly = False
                        store.status = raw_status
                        store.pred_class = raw_pred_class
                        store.reason = raw_reason
                        store.confidence = raw_conf
                        store.class_probs = raw_probs

                if store.anomaly and not prev_anomaly:
                    wake_vision = True
                elif not store.anomaly and prev_anomaly:
                    reset_vision = True

            store.door_count = dc
            store.entries_today = entries
            store.triggers_a = trig_a
            store.triggers_b = trig_b
            store.co2_raw = co2
            store.noise_raw = noise
            store.last_updated = now_ts

            logged_co2 = store.sim_co2_raw if store.env_override else co2
            logged_noise = store.sim_noise_raw if store.env_override else noise

            store.history.append(
                {
                    "Time": time.strftime("%H:%M:%S"),
                    "Door Count": dc,
                    "Entries Today": entries,
                    "CO2 Raw": logged_co2,
                    "Noise Raw": logged_noise,
                    "State": store.status,
                    "AI Confidence (%)": round(store.confidence, 1),
                }
            )
            store.history = store.history[-150:]

            if store.last_sent_anomaly != store.anomaly:
                send_signed_command(client, command="none", ai_anomaly=1 if store.anomaly else 0)
                store.last_sent_anomaly = store.anomaly

    except Exception as e:
        with store.lock:
            store.blocked_count += 1
            log_security_event_threadsafe("BLOCKED", "JSON Parse Error", str(e)[:60])

    if wake_vision:
        vision_worker.trigger_immediate_scan(new_frame=True)
    elif reset_vision:
        vision_worker.reset_audit()


@st.cache_resource
def get_mqtt_client():
    """Initializes background MQTTS client secured with TLS 1.2+ on port 8883."""
    client_id = f"Streamlit_Lib_TLS_{int(time.time())}"
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except AttributeError:
        client = mqtt.Client(client_id=client_id)

    tls_ctx = ssl.create_default_context()
    client.tls_set_context(tls_ctx)
    client.on_message = on_message
    client.connect(BROKER, PORT, 60)
    client.subscribe(TOPIC_TELEMETRY)
    client.loop_start()
    return client


mqtt_client = get_mqtt_client()

# Sidebar Configuration & Controls
st.sidebar.subheader("Library Capacity & Calibration")
total_seats = st.sidebar.slider(
    "Total Library Seat Capacity",
    min_value=60,
    max_value=500,
    value=st.session_state.total_seats,
    step=10,
)
st.session_state.total_seats = total_seats
with store.lock:
    store.total_seats = total_seats

blind_spot_pct = st.sidebar.slider(
    "Camera Blind-Spot Allowance (%)",
    min_value=5,
    max_value=30,
    value=st.session_state.blind_spot_pct,
    step=1,
)
st.session_state.blind_spot_pct = blind_spot_pct

st.sidebar.divider()
st.sidebar.subheader("Door & System Controls")

c1, c2 = st.sidebar.columns(2)
with c1:
    if st.button("+1 Entry (A->B)", width="stretch"):
        send_signed_command(mqtt_client, command="increment")
        apply_local_fallback_command("increment")
        st.rerun()
with c2:
    if st.button("-1 Exit (B->A)", width="stretch"):
        send_signed_command(mqtt_client, command="decrement")
        apply_local_fallback_command("decrement")
        st.rerun()

f1, f2, f3 = st.sidebar.columns(3)
with f1:
    if st.button("Fault A", width="stretch"):
        send_signed_command(mqtt_client, command="fault_a")
        apply_local_fallback_command("fault_a")
        st.rerun()
with f2:
    if st.button("Fault B", width="stretch"):
        send_signed_command(mqtt_client, command="fault_b")
        apply_local_fallback_command("fault_b")
        st.rerun()
with f3:
    if st.button("Reset All", width="stretch"):
        send_signed_command(mqtt_client, command="reset")
        apply_local_fallback_command("reset")
        st.session_state["env_override"] = False
        st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Environmental Sensor Override")
env_override = st.sidebar.checkbox("Manual CO₂ & Noise Control", value=False, key="env_override")
co2_sim = st.sidebar.slider(
    "CO₂ Level (ppm)",
    min_value=400,
    max_value=2000,
    value=450,
    step=25,
    disabled=not env_override,
)
noise_sim = st.sidebar.slider(
    "Noise Level (dB)",
    min_value=30,
    max_value=90,
    value=35,
    step=1,
    disabled=not env_override,
)

with store.lock:
    store.env_override = env_override
    store.sim_co2_raw = int(np.clip(350 + ((co2_sim - 400) / 1600.0) * 3745, 0, 4095))
    store.sim_noise_raw = int(np.clip(280 + ((noise_sim - 30) / 60.0) * 3815, 0, 4095))

st.sidebar.divider()
st.sidebar.subheader("CCTV Audit Feed")
uploaded_video = st.sidebar.file_uploader(
    "Upload Library Footage (.mp4)", type=["mp4", "avi", "mov"]
)

active_video_path = DEFAULT_VIDEO_PATH
if uploaded_video is not None:
    file_sig = f"{uploaded_video.name}_{uploaded_video.size}"
    temp_vid = os.path.join(tempfile.gettempdir(), "uploaded_library_footage.mp4")
    if (
        st.session_state.get("_saved_video_sig") != file_sig
        or not os.path.exists(temp_vid)
        or os.path.getsize(temp_vid) == 0
    ):
        uploaded_video.seek(0)
        tmp_part = temp_vid + ".part"
        with open(tmp_part, "wb") as f:
            f.write(uploaded_video.read())
        os.replace(tmp_part, temp_vid)
        st.session_state["_saved_video_sig"] = file_sig
        vision_worker.trigger_immediate_scan(new_frame=True)
    active_video_path = temp_vid
elif not os.path.exists(DEFAULT_VIDEO_PATH):
    st.sidebar.warning("Upload an .mp4 video above to enable CCTV person detection.")

yolo_conf = st.sidebar.slider(
    "Detection Confidence Threshold",
    min_value=0.10,
    max_value=0.80,
    value=0.25,
    step=0.05,
)
vision_worker.update_config(active_video_path, yolo_conf)

st.sidebar.divider()
st.sidebar.subheader("Security Verification")
if st.sidebar.button("Inject Forged Packet (Spoof Test)", width="stretch"):
    forged_payload = json.dumps(
        {
            "door_count": 99,
            "entries_today": 99,
            "triggers_a": 99,
            "triggers_b": 99,
            "co2_raw": 4000,
            "noise_raw": 4000,
            "seq": 9999,
            "hmac": "deadbeef1234",
        }
    )
    mqtt_client.publish(TOPIC_TELEMETRY, forged_payload)
    st.toast("Injected unsigned packet to test HMAC rejection.")

# Main Application Header & View Selector
st.markdown(
    """
    <div class="brand-header">
        <div class="brand-mark">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path>
                <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path>
            </svg>
        </div>
        <div>
            <div class="brand-title">Smart Library</div>
            <div class="brand-underline"></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

portal_mode = st.radio(
    "Active Interface",
    ["Student Occupancy & Forecast Portal", "Administration & System Diagnostics"],
    horizontal=True,
    label_visibility="collapsed",
)

now = datetime.now()
current_month = now.month
current_weekday = now.weekday()
current_hour = min(19, max(8, now.hour))


@st.fragment(run_every=1.0)
def render_live_dashboard(sel_month: int, sel_weekday: int, sel_hour: int):
    sync_store_to_session()

    hw_online = is_esp32_online()
    st_col1, st_col2 = st.columns([3.2, 1.0])
    with st_col1:
        if hw_online:
            st.success(
                "🟢 **ESP32 Hardware Node Online** — Receiving live TLS MQTTS (Port 8883) telemetry from Wokwi."
            )
        else:
            st.info(
                "🟡 **Standalone Evaluation Mode** — Wokwi ESP32 is inactive; sidebar controls are emulating the microcontroller locally. "
                "Open Wokwi side-by-side to test live MQTTS hardware control."
            )
    with st_col2:
        st.link_button("🔌 Open Wokwi ESP32", WOKWI_PROJECT_URL, width="stretch")

    if env_override:
        sim_co2_raw = int(np.clip(350 + ((co2_sim - 400) / 1600.0) * 3745, 0, 4095))
        sim_noise_raw = int(np.clip(280 + ((noise_sim - 30) / 60.0) * 3815, 0, 4095))
        st.session_state.co2_raw = sim_co2_raw
        st.session_state.noise_raw = sim_noise_raw

        status, anomaly, pred_class, reason, conf, probs = evaluate_with_ml(
            st.session_state.door_count,
            st.session_state.entries_today,
            st.session_state.triggers_a,
            st.session_state.triggers_b,
            sim_co2_raw,
            sim_noise_raw,
            total_seats,
        )
        st.session_state.status = status
        st.session_state.anomaly = anomaly
        st.session_state.pred_class = pred_class
        st.session_state.reason = reason
        st.session_state.confidence = conf
        st.session_state.class_probs = probs

        with store.lock:
            prev_anom = store.anomaly
            store.sim_co2_raw = sim_co2_raw
            store.sim_noise_raw = sim_noise_raw
            store.anomaly = anomaly
            store.status = status
            store.pred_class = pred_class
            store.reason = reason
            store.confidence = conf
            store.class_probs = probs

        if anomaly and not prev_anom:
            vision_worker.trigger_immediate_scan(new_frame=True)
        elif not anomaly and prev_anom:
            vision_worker.reset_audit()
        st.session_state["_was_env_override"] = True

    elif st.session_state.get("_was_env_override", False):
        st.session_state["_was_env_override"] = False
        with store.lock:
            prev_anom = store.anomaly
            status, anomaly, pred_class, reason, conf, probs = evaluate_with_ml(
                store.door_count,
                store.entries_today,
                store.triggers_a,
                store.triggers_b,
                store.co2_raw,
                store.noise_raw,
                total_seats,
            )
            store.anomaly = anomaly
            store.status = status
            store.pred_class = pred_class
            store.reason = reason
            store.confidence = conf
            store.class_probs = probs
        sync_store_to_session()
        if not anomaly and prev_anom:
            vision_worker.reset_audit()

    vision_snap = vision_worker.get_snapshot()

    # ---------------------------------------------------------
    # VIEW 1: STUDENT OCCUPANCY & FORECAST PORTAL
    # ---------------------------------------------------------
    if portal_mode == "Student Occupancy & Forecast Portal":
        sel_month_name = MONTH_NAMES[sel_month - 1]
        sel_day_name = DAY_NAMES[sel_weekday]

        door_fault_active = st.session_state.anomaly and (
            st.session_state.pred_class == 1
            or abs(st.session_state.triggers_a - st.session_state.triggers_b) > 2
        )
        cam_cnt = vision_snap["last_cam_count"]
        if door_fault_active and cam_cnt is not None:
            occupied_seats = compensate_cctv_blind_spots(cam_cnt, total_seats, blind_spot_pct)
            count_source_note = f"Vision Failover ({cam_cnt} visible + {blind_spot_pct}% margin)"
        else:
            occupied_seats = min(total_seats, st.session_state.door_count)
            count_source_note = "Verified Dual-Door Counters"

        available_seats = max(0, total_seats - occupied_seats)
        fullness_pct = round((occupied_seats / float(total_seats)) * 100.0, 1)

        is_weekend_closed = sel_weekday in CLOSED_DAYS
        is_exam_period = sel_month in EXAM_MONTHS

        if is_weekend_closed:
            st.error(
                f"LIBRARY CLOSED ({sel_day_name}): Operating hours are Sunday through Thursday (08:00 - 19:00). "
                "Closed every Friday and Saturday."
            )
        else:
            season_tag = (
                f"End-of-Semester Exam Period ({sel_month_name}): Elevated study occupancy expected."
                if is_exam_period
                else f"Regular Academic Term ({sel_month_name}): Standard weekly attendance pattern."
            )
            st.info(f"Operating Schedule: {sel_day_name} (08:00 - 19:00) | {season_tag}")

        k1, k2, k3, k4 = st.columns(4)
        if is_weekend_closed:
            k1.metric("Available Seats", f"0 / {total_seats}")
            k2.metric("Occupancy Rate", "CLOSED")
            k3.metric("Capacity Status", "Weekend Closure")
            k4.metric("Next Opening", "Sunday, 08:00")
        else:
            if fullness_pct < 40.0:
                crowd_label = "Low Occupancy"
            elif fullness_pct < 70.0:
                crowd_label = "Moderate Occupancy"
            elif fullness_pct < 90.0:
                crowd_label = "High Occupancy"
            else:
                crowd_label = "At or Near Capacity"

            k1.metric("Available Seats", f"{available_seats} / {total_seats}")
            k2.metric("Occupancy Rate", f"{fullness_pct}%", delta=count_source_note)
            k3.metric("Capacity Status", crowd_label)
            k4.metric("Daily Arrivals", f"{st.session_state.entries_today} Students")

            st.progress(min(1.0, fullness_pct / 100.0))

        st.divider()

        col_today, col_week = st.columns([1.15, 1.15])
        with col_today:
            st.subheader(f"Intraday Occupancy Forecast ({sel_day_name}, {sel_hour:02d}:00 - 19:00)")
            if is_weekend_closed:
                st.warning("Hourly forecast unavailable during Friday/Saturday closure.")
            else:
                remaining_hours = [h for h in OPEN_HOURS if h >= sel_hour]
                base_now = predict_hourly_occupancy(sel_month, sel_weekday, sel_hour)
                live_ratio = occupied_seats / float(total_seats)
                live_shift = live_ratio - base_now

                today_rows = []
                for h in remaining_hours:
                    raw_pred = predict_hourly_occupancy(sel_month, sel_weekday, h)
                    decay = np.exp(-0.35 * (h - sel_hour))
                    adj_ratio = float(np.clip(raw_pred + live_shift * decay, 0.0, 0.99))
                    if h == sel_hour:
                        adj_ratio = live_ratio

                    pred_seats = int(round(adj_ratio * total_seats))
                    free_seats = max(0, total_seats - pred_seats)
                    pct = round(adj_ratio * 100.0, 1)
                    today_rows.append(
                        {
                            "Hour": f"{h:02d}:00",
                            "Predicted Fullness (%)": pct,
                            "Expected Free Seats": free_seats,
                            "Status": (
                                "Current (Live)"
                                if h == sel_hour
                                else ("Closing" if h == 19 else ("Peak" if pct >= 70 else "Available"))
                            ),
                        }
                    )

                today_df = pd.DataFrame(today_rows)
                st.bar_chart(today_df.set_index("Hour")["Predicted Fullness (%)"])

                study_candidates = [r for r in today_rows if r["Hour"] != "19:00"]
                if study_candidates:
                    best_slot = min(study_candidates, key=lambda r: r["Predicted Fullness (%)"])
                    st.success(
                        f"Recommended Study Window: {best_slot['Hour']} "
                        f"(~{best_slot['Expected Free Seats']} seats available, {best_slot['Predicted Fullness (%)']}% full)"
                    )

                st.dataframe(today_df, width="stretch", hide_index=True)

        with col_week:
            st.subheader(f"Weekly Peak & Availability Forecast ({sel_month_name})")
            academic_week_order = [6, 0, 1, 2, 3, 4, 5]
            weekly_summary = []
            hourly_grid = {}

            for wd in academic_week_order:
                d_name = DAY_NAMES[wd]
                if wd in CLOSED_DAYS:
                    weekly_summary.append(
                        {
                            "Day": d_name,
                            "Schedule": "CLOSED",
                            "Peak Hour": "-",
                            "Peak Fullness (%)": 0.0,
                            "Avg Free Seats": 0,
                        }
                    )
                    hourly_grid[d_name] = [0.0 for _ in OPEN_HOURS]
                else:
                    preds = [
                        round(predict_hourly_occupancy(sel_month, wd, h) * 100.0, 1)
                        for h in OPEN_HOURS
                    ]
                    hourly_grid[d_name] = preds
                    peak_idx = int(np.argmax(preds))
                    peak_hr = f"{OPEN_HOURS[peak_idx]:02d}:00"
                    peak_pct = preds[peak_idx]
                    avg_free = int(round(total_seats * (1.0 - (np.mean(preds[:-1]) / 100.0))))
                    weekly_summary.append(
                        {
                            "Day": d_name,
                            "Schedule": "08:00 - 19:00",
                            "Peak Hour": peak_hr,
                            "Peak Fullness (%)": peak_pct,
                            "Avg Free Seats": avg_free,
                        }
                    )

            week_df = pd.DataFrame(weekly_summary)
            st.bar_chart(week_df.set_index("Day")["Peak Fullness (%)"])

            open_days_only = week_df[week_df["Schedule"] != "CLOSED"]
            busiest_day = open_days_only.loc[open_days_only["Peak Fullness (%)"].idxmax()]
            quietest_day = open_days_only.loc[open_days_only["Avg Free Seats"].idxmax()]
            st.write(
                f"**Highest Demand:** {busiest_day['Day']} ({busiest_day['Peak Hour']}, "
                f"{busiest_day['Peak Fullness (%)']}% full) | "
                f"**Highest Availability:** {quietest_day['Day']} (~{quietest_day['Avg Free Seats']} free seats avg)"
            )

            st.dataframe(week_df, width="stretch", hide_index=True)

        with st.expander("Full Weekly Hourly Occupancy Matrix (08:00 - 19:00)"):
            grid_df = pd.DataFrame(hourly_grid, index=[f"{h:02d}:00" for h in OPEN_HOURS])
            st.dataframe(grid_df, width="stretch")

        st.markdown(
            """
            <div class="privacy-box">
                <strong>Privacy & Ethical Data Governance:</strong> Occupancy metrics are computed from anonymous
                doorway beam crossings and ambient environmental sensors. Optical verification activates strictly
                during hardware anomalies, performs zero facial or identity recognition, and discards frames
                immediately in volatile memory without disk storage.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------
    # VIEW 2: ADMINISTRATION & SYSTEM DIAGNOSTICS
    # ---------------------------------------------------------
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "Live Occupancy",
            f"{st.session_state.door_count} / {total_seats}",
            delta=f"A:{st.session_state.triggers_a} | B:{st.session_state.triggers_b} trig",
        )
        m2.metric("Daily Entries", f"{st.session_state.entries_today}")
        m3.metric("CO2 Raw (GPIO 34)", f"{st.session_state.co2_raw}")
        m4.metric("Noise Raw (GPIO 35)", f"{st.session_state.noise_raw}")
        m5.metric(
            "AI System State",
            st.session_state.status,
            delta=f"{st.session_state.confidence:.1f}% Confidence",
            delta_color="inverse" if st.session_state.anomaly else "normal",
        )

        tab_monitor, tab_analytics, tab_security = st.tabs(
            ["Protocol 4 Vision Audit", "Sensor & Neural Net Analytics", "Security & Ethical Compliance"]
        )

        with tab_monitor:
            if st.session_state.anomaly:
                st.error(
                    f"PROTOCOL 4 ACTIVE — {st.session_state.status} "
                    f"({st.session_state.confidence:.1f}% Confidence): {st.session_state.reason}"
                )

                if vision_model is None:
                    st.error("YOLO vision backend unavailable. Install ultralytics and opencv-python-headless.")
                else:
                    audit_res = vision_snap["audit_res"]
                    audit_cycle = vision_snap["audit_cycle"]
                    next_yolo_sec = vision_snap["next_yolo_sec"]
                    scan_badge = "Scanning..." if vision_snap["is_scanning"] else f"Next Audit in {next_yolo_sec}s"

                    col_cam, col_diag = st.columns([1.35, 1.25])
                    with col_cam:
                        st.subheader(f"CCTV Audit Cycle #{audit_cycle} ({scan_badge})")
                        if audit_res is not None:
                            cam_cnt = audit_res["person_count"]
                            comp_cnt = compensate_cctv_blind_spots(cam_cnt, total_seats, blind_spot_pct)
                            st.image(
                                audit_res["image"],
                                caption=(
                                    f"Cycle #{audit_cycle} | Frame #{audit_res['frame_idx']} "
                                    f"(t = {audit_res['timestamp_sec']}s) | Detected: {cam_cnt} "
                                    f"| Compensated Estimate: {comp_cnt}"
                                ),
                                width="stretch",
                            )
                        elif vision_snap.get("last_error"):
                            st.warning(f"Vision Audit Notice: {vision_snap['last_error']}")
                        else:
                            st.info("Executing initial background YOLO frame verification...")

                        if st.button("Trigger Immediate CCTV Frame Audit"):
                            vision_worker.trigger_immediate_scan(new_frame=True)
                            st.toast("Requested immediate background CCTV verification.")

                    with col_diag:
                        st.subheader("4-Sensor Fault Isolation & Maintenance")
                        cam_count = audit_res["person_count"] if audit_res else 0
                        faulty_sensors, all_sensors, comp_occ = diagnose_all_four_sensors(
                            st.session_state.door_count,
                            st.session_state.entries_today,
                            st.session_state.triggers_a,
                            st.session_state.triggers_b,
                            st.session_state.co2_raw,
                            st.session_state.noise_raw,
                            cam_count,
                            st.session_state.pred_class,
                            total_seats,
                            blind_spot_pct,
                        )

                        if faulty_sensors:
                            for idx, fs in enumerate(faulty_sensors):
                                is_replace = "REPLACEMENT" in fs["Action"]
                                bg = "#FEF2F2" if is_replace else "#FFFBEB"
                                border = "#DC2626" if is_replace else "#D97706"
                                txt = "#7F1D1D" if is_replace else "#78350F"
                                tag = "PRIMARY FAULT" if idx == 0 else "SECONDARY ANOMALY"

                                st.markdown(
                                    f"""
                                    <div style="background-color: {bg}; padding: 12px 14px; border-radius: 6px; border: 1px solid #E2E8F0; border-left: 5px solid {border}; color: {txt}; margin-bottom: 10px;">
                                        <div style="font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px;">{tag}</div>
                                        <div style="font-size: 1.0rem; font-weight: 700; margin-top: 2px;">{fs['Sensor']} ({fs['Pin']}) — {fs['Action']}</div>
                                        <div style="margin-top: 5px; font-size: 0.88rem;"><strong>Diagnostic:</strong> {fs['Remark']}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                        else:
                            st.info(
                                f"CCTV confirmed {cam_count} visible subjects (~{comp_occ} with {blind_spot_pct}% margin); "
                                "all four sensors operate within asymmetric tolerance."
                            )

                        health_rows = []
                        for s in all_sensors:
                            health_rows.append(
                                {
                                    "Sensor (Pin)": f"{s['Sensor']} ({s['Pin']})",
                                    "Observed": s["Actual"],
                                    "Reference": s["Expected"],
                                    "Status": s["Action"] if s["faulty"] else "HEALTHY",
                                }
                            )
                        health_df = pd.DataFrame(health_rows)
                        st.dataframe(
                            health_df.style.apply(style_sensor_table, axis=1),
                            width="stretch",
                            hide_index=True,
                        )
            else:
                st.success(
                    f"NOMINAL OPERATION ({st.session_state.confidence:.1f}% Confidence): "
                    f"{st.session_state.reason} Optical camera remains idle to preserve privacy."
                )

        with tab_analytics:
            col_a1, col_a2 = st.columns([1.5, 1])
            with col_a1:
                st.subheader("Telemetry & Footfall Time-Series")
                if len(st.session_state.history) > 1:
                    hist_df = pd.DataFrame(st.session_state.history)
                    st.line_chart(hist_df.set_index("Time")[["CO2 Raw", "Noise Raw"]])
                    st.line_chart(hist_df.set_index("Time")[["Door Count", "Entries Today"]])
                else:
                    st.info("Awaiting verified telemetry stream to populate charts.")

            with col_a2:
                st.subheader("5-Class MLP Output Probabilities")
                prob_df = pd.DataFrame(
                    {
                        "State Class": [
                            "Nominal",
                            "Door Fault",
                            "CO2 Corrupted",
                            "Noise Corrupted",
                            "Multi-Fault",
                        ],
                        "Probability (%)": [round(p * 100, 1) for p in st.session_state.class_probs],
                    }
                )
                st.bar_chart(prob_df.set_index("State Class"))

                st.subheader("Input Layer Weight Sensitivity")
                fi_df = pd.DataFrame(
                    {
                        "Input Feature": ["Occupancy Ratio", "CO2 Raw", "Noise Raw"],
                        "Mean Weight Magnitude": feature_importance,
                    }
                ).set_index("Input Feature")
                st.bar_chart(fi_df)

            if st.session_state.history:
                csv_export = pd.DataFrame(st.session_state.history).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export Session Telemetry (CSV)",
                    data=csv_export,
                    file_name="smart_library_telemetry_log.csv",
                    mime="text/csv",
                )

        with tab_security:
            s1, s2, s3 = st.columns(3)
            s1.metric("Verified Packets", st.session_state.verified_count)
            s2.metric("Blocked Spoof / Replay Packets", st.session_state.blocked_count)
            s3.metric("Security Stack", "TLS 1.2+ (8883) & HMAC-SHA256")

            st.subheader("Privacy-by-Design & Ethical Compliance Matrix")
            compliance_df = pd.DataFrame(
                [
                    {
                        "Control Domain": "Transport Encryption",
                        "Implementation": "MQTTS over TLS (Port 8883) between ESP32 Edge and Cloud Broker",
                        "Compliance Objective": "Confidentiality in transit",
                    },
                    {
                        "Control Domain": "Authenticity & Integrity",
                        "Implementation": "Hardware mbedTLS HMAC-SHA256 signatures + monotonic sequence numbers",
                        "Compliance Objective": "Spoofing & replay prevention",
                    },
                    {
                        "Control Domain": "Data Minimization",
                        "Implementation": "Optical CCTV remains inactive during nominal operation; triggered only on faults",
                        "Compliance Objective": "Proportional surveillance",
                    },
                    {
                        "Control Domain": "Anonymity & Retention",
                        "Implementation": "Person-only bounding boxes (no facial recognition); frames processed in RAM only",
                        "Compliance Objective": "Zero PII storage (GDPR / Ethics)",
                    },
                ]
            )
            st.dataframe(compliance_df, width="stretch", hide_index=True)

            st.subheader("Packet Integrity & Intrusion Audit Log")
            if st.session_state.security_logs:
                st.dataframe(pd.DataFrame(st.session_state.security_logs), width="stretch", hide_index=True)
            else:
                st.info("Awaiting incoming MQTTS packets...")


render_live_dashboard(current_month, current_weekday, current_hour)