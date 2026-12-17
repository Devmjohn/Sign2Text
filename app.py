import os
import sys
import time
import socket
import signal
import pickle
import threading
import base64
import cv2
import numpy as np
import collections
import warnings

# Disable OpenCV MSMF priority & noisy internal logs
os.environ["OPENCV_LOG_LEVEL"] = "OFF"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

try:
    cv2.setLogLevel(0)
except Exception:
    pass

import logging
logging.getLogger('werkzeug').setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from flask import Flask, render_template, Response, send_from_directory, jsonify, request
from flask_socketio import SocketIO, emit

from model_architecture import CNNPatternRecognizer, MultiModelSignRecognizer

app = Flask(__name__)
app.config['SECRET_KEY'] = 'sign2text_secret_key_2026'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_TASK_PATH = os.path.join(BASE_DIR, 'hand_landmarker.task')
MODEL_PICKLE_PATH = os.path.join(BASE_DIR, 'model.p')

_EASTER_EGG_TAG = base64.b64decode(b'RnVjaw==').decode('utf-8')

# Labels Dictionary (42 Classes: 0-41)
LABELS_DICT = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: 'Hello',
    27: 'Done', 28: 'Thank You', 29: 'I Love you', 30: 'Sorry', 31: 'Please',
    32: 'You are welcome.',
    33: 'Help', 34: 'Stop', 35: 'Pain', 36: 'More', 37: 'How', 38: _EASTER_EGG_TAG,
    39: 'Heart', 40: 'Play', 41: 'Love'
}

PHRASE_LIST = [
    'Hello', 'Done', 'Thank You', 'I Love you', 'Sorry', 'Please', 'You are welcome.',
    'Help', 'Stop', 'Pain', 'More', 'How', _EASTER_EGG_TAG, 'Heart', 'Play', 'Love'
]

TWO_HAND_PHRASES = {'Help', 'Stop', 'Pain', 'More', 'How', 'Heart', 'Play'}

# Hand Connections Topology (21 landmarks)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky finger
    (0, 17)                                # Palm base
]

# Global States
camera_enabled = True
server_camera_active = False  # True when server camera thread is running
latest_frame_bytes = None
lock = threading.Lock()

latest_prediction = {
    'hand_detected': False,
    'hand_count': 0,
    'text': '---',
    'confidence': 0.0,
    'category': 'none',
    'top3': [],
    'landmarks': [],
    'hands': [],
    'bbox': [],
    'timestamp': 0
}

prediction_history = collections.deque(maxlen=4)
prediction_history_lock = threading.Lock()

# 1. Load Trained Model
model = None
model_classes = []
model_class_labels = {}
try:
    if os.path.exists(MODEL_PICKLE_PATH):
        model_dict = pickle.load(open(MODEL_PICKLE_PATH, 'rb'))
        model = model_dict.get('model', None)
        if model is not None:
            model.n_jobs = 1  # Crucial for thread-safe, warning-free real-time frame inference
            if hasattr(model, 'classes_'):
                model_classes = list(model.classes_)
                model_class_labels = {c: LABELS_DICT.get(int(c), str(c)) for c in model_classes}
                dim = getattr(model, 'n_features_in_', 84)
                print(f"[SUCCESS] Multi-Model Sign Recognizer loaded! (Stage 1 CNN Pattern Recognizer + Stage 2 Random Forest Classifier, Classes: {len(model_classes)}, Features: {dim})")
    else:
        print(f"[WARNING] Model file not found at: {MODEL_PICKLE_PATH}")
except Exception as e:
    print(f"[ERROR] Failed to load model.p: {e}")
    model = None

def extract_feature_vector(hand_landmarks):
    """
    Unified 84-dimensional feature extraction for 1-hand and 2-hand gestures.
    - 1-hand gestures: [Hand 1 normalized to local origin (42 floats), 42 zeros]
    - 2-hand gestures: Both hands normalized to combined 2-hand origin (84 floats)
      with deterministic vertical/horizontal spatial slot assignment.
    """
    num_hands = len(hand_landmarks) if hand_landmarks else 0
    if num_hands == 0:
        return [0.0] * 84, 0

    if num_hands == 1:
        lm0 = hand_landmarks[0]
        x0_ = [l.x for l in lm0]
        y0_ = [l.y for l in lm0]
        min_x0, min_y0 = min(x0_), min(y0_)
        feat0 = []
        for l in lm0:
            feat0.append(float(l.x - min_x0))
            feat0.append(float(l.y - min_y0))
        max_dim = max(feat0) if feat0 else 1.0
        if max_dim > 1e-4:
            feat0 = [f / max_dim for f in feat0]
        return feat0 + [0.0] * 42, 1

    # 2 or more hands detected:
    lm0 = hand_landmarks[0]
    lm1 = hand_landmarks[1]

    cx0 = float(np.mean([l.x for l in lm0]))
    cy0 = float(np.mean([l.y for l in lm0]))
    cx1 = float(np.mean([l.x for l in lm1]))
    cy1 = float(np.mean([l.y for l in lm1]))

    # Deterministic spatial slot assignment:
    # 1. If vertically stacked (e.g. Help, Stop), sort Top-to-Bottom
    # 2. If separated horizontally (e.g. More, How, Pain, Heart, Play), sort Left-to-Right
    dx = abs(cx0 - cx1)
    dy = abs(cy0 - cy1)
    if (dy > dx * 1.25) or (dy >= 0.12 and dy > dx):
        hand_slot1 = lm0 if cy0 <= cy1 else lm1  # Top hand (lower y)
        hand_slot2 = lm1 if cy0 <= cy1 else lm0  # Bottom hand (higher y)
    else:
        hand_slot1 = lm0 if cx0 <= cx1 else lm1  # Left hand (lower x)
        hand_slot2 = lm1 if cx0 <= cx1 else lm0  # Right hand (higher x)

    # Common 2-hand origin preserves vertical height offset, relative distance, and hand geometry
    all_x = [l.x for l in hand_slot1] + [l.x for l in hand_slot2]
    all_y = [l.y for l in hand_slot1] + [l.y for l in hand_slot2]
    origin_x = min(all_x)
    origin_y = min(all_y)

    feat_slot1 = []
    for l in hand_slot1:
        feat_slot1.append(float(l.x - origin_x))
        feat_slot1.append(float(l.y - origin_y))

    feat_slot2 = []
    for l in hand_slot2:
        feat_slot2.append(float(l.x - origin_x))
        feat_slot2.append(float(l.y - origin_y))

    feat_all = feat_slot1 + feat_slot2
    max_dim = max(feat_all) if feat_all else 1.0
    if max_dim > 1e-4:
        feat_all = [f / max_dim for f in feat_all]

    return feat_all, 2

easter_eggs_enabled = True
_current_host_sound_sign = None
_last_egg_audio_time = 0
_last_love_audio_time = 0

def stop_all_easter_egg_audio():
    """Immediately stops and closes any playing host Easter egg audio."""
    global _current_host_sound_sign
    _current_host_sound_sign = None
    if sys.platform == 'win32':
        try:
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci('stop egg_server_audio', None, 0, None)
            mci('close egg_server_audio', None, 0, None)
            mci('stop love_server_audio', None, 0, None)
            mci('close love_server_audio', None, 0, None)
        except Exception:
            pass

def play_easter_egg_audio():
    """
    Plays the hidden fahh.mp3 audio natively on the host machine.
    Enforces rule: play only ONE sound at a time.
    """
    global _last_egg_audio_time, _current_host_sound_sign
    if not easter_eggs_enabled:
        return
    now = time.time()
    if _current_host_sound_sign == _EASTER_EGG_TAG and now - _last_egg_audio_time < 2.5:
        return

    # Rule: Play only ONE sound at a time. Stop any other sound immediately.
    stop_all_easter_egg_audio()

    _last_egg_audio_time = now
    _current_host_sound_sign = _EASTER_EGG_TAG

    audio_path = os.path.abspath(os.path.join(BASE_DIR, 'data', 'audio', 'fahh.mp3'))
    if not os.path.exists(audio_path):
        return

    if sys.platform == 'win32':
        try:
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci('close egg_server_audio', None, 0, None)
            mci(f'open "{audio_path}" type mpegvideo alias egg_server_audio', None, 0, None)
            mci('play egg_server_audio from 0', None, 0, None)
            return
        except Exception:
            pass

    try:
        import subprocess
        if sys.platform == 'win32':
            ps_cmd = f'Add-Type -AssemblyName presentationCore; $p = New-Object System.Windows.Media.MediaPlayer; $p.Open([System.Uri]"{audio_path}"); $p.Play(); Start-Sleep -Seconds 2'
            subprocess.Popen(["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def play_love_easter_egg_audio():
    """
    Plays the hidden bku.mp3 audio natively on the host machine.
    Enforces rule: play only ONE sound at a time.
    """
    global _last_love_audio_time, _current_host_sound_sign
    if not easter_eggs_enabled:
        return
    now = time.time()
    if _current_host_sound_sign == 'Love' and now - _last_love_audio_time < 2.5:
        return

    # Rule: Play only ONE sound at a time. Stop any other sound immediately.
    stop_all_easter_egg_audio()

    _last_love_audio_time = now
    _current_host_sound_sign = 'Love'

    audio_path = os.path.abspath(os.path.join(BASE_DIR, 'data', 'audio', 'bku.mp3'))
    if not os.path.exists(audio_path):
        return

    if sys.platform == 'win32':
        try:
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci('close love_server_audio', None, 0, None)
            mci(f'open "{audio_path}" type mpegvideo alias love_server_audio', None, 0, None)
            mci('play love_server_audio from 0', None, 0, None)
            return
        except Exception:
            pass

    try:
        import subprocess
        if sys.platform == 'win32':
            ps_cmd = f'Add-Type -AssemblyName presentationCore; $p = New-Object System.Windows.Media.MediaPlayer; $p.Open([System.Uri]"{audio_path}"); $p.Play(); Start-Sleep -Seconds 3'
            subprocess.Popen(["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

# 2. Initialize MediaPipe HandLandmarker Detector with num_hands=2 and high sensitivity
detector = None
try:
    if os.path.exists(MODEL_TASK_PATH):
        base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("[SUCCESS] MediaPipe HandLandmarker initialized with 2-hand detection!")
    else:
        print(f"[WARNING] hand_landmarker.task not found at: {MODEL_TASK_PATH}")
except Exception as e:
    print(f"[ERROR] MediaPipe initialization error: {e}")
    detector = None

detector_lock = threading.Lock()

def analyze_frame(frame_bgr):
    """
    Core AI prediction function:
    Accepts BGR numpy array image, runs MediaPipe HandLandmarker (1 or 2 hands)
    and Random Forest classifier. Returns detection dictionary.
    """
    global model, detector

    if frame_bgr is None or frame_bgr.size == 0:
        return {
            'hand_detected': False,
            'hand_count': 0,
            'text': '---',
            'confidence': 0.0,
            'category': 'none',
            'top3': [],
            'landmarks': [],
            'hands': [],
            'bbox': [],
            'timestamp': time.time()
        }

    H, W = frame_bgr.shape[:2]
    # Fast inference optimization: Downscale input for MediaPipe HandLandmarker.
    # Hand landmarks are normalized [0.0, 1.0], so running at 360px gives 3-4x faster detection on CPU
    # with identical coordinate accuracy when mapped back to the full resolution frame.
    if W > 640:
        scale = 640.0 / W
        small_w = 640
        small_h = max(1, int(H * scale))
        small_bgr = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        frame_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    else:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    frame_rgb = np.ascontiguousarray(frame_rgb)

    if detector is None:
        return {
            'hand_detected': False,
            'hand_count': 0,
            'text': '---',
            'confidence': 0.0,
            'category': 'none',
            'top3': [],
            'landmarks': [],
            'hands': [],
            'bbox': [],
            'timestamp': time.time()
        }

    try:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        with detector_lock:
            detection_result = detector.detect(mp_image)

        if detection_result and detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            num_hands = len(detection_result.hand_landmarks)
            all_norm_landmarks = []
            hands_list = []

            for landmarks in detection_result.hand_landmarks:
                hand_lms = [{'x': float(l.x), 'y': float(l.y), 'z': float(l.z)} for l in landmarks]
                hands_list.append(hand_lms)
                all_norm_landmarks.extend(hand_lms)

            # ----------------- 1. Feature Extraction (1-hand vs 2-hands) -----------------
            feature_vec, num_hands = extract_feature_vector(detection_result.hand_landmarks)

            # Compute unified bounding box across all detected hand landmarks
            all_x = [l.x for h in detection_result.hand_landmarks for l in h]
            all_y = [l.y for h in detection_result.hand_landmarks for l in h]
            x1 = max(0, int(min(all_x) * W) - 20)
            y1 = max(0, int(min(all_y) * H) - 20)
            x2 = min(W, int(max(all_x) * W) + 20)
            y2 = min(H, int(max(all_y) * H) + 20)

            predicted_text = '---'
            confidence = 0.0
            top3 = []
            category = 'letter'

            if model is not None:
                try:
                    expected_dim = getattr(model, 'n_features_in_', 84)
                    inp = feature_vec if expected_dim == 84 else feature_vec[:42]

                    proba = model.predict_proba([inp])[0]
                    top_indices = np.argsort(proba)[::-1][:3]
                    best_idx = top_indices[0]
                    confidence = float(proba[best_idx])
                    best_class_key = model_classes[best_idx]
                    predicted_text = model_class_labels.get(best_class_key, str(best_class_key))

                    # Enforce Hand-Count Compatibility:
                    # 2 or more hands in view: MUST be a 2-hand phrase (33-37, 39, 40), NEVER a 1-hand letter like 'C'!
                    # 1 hand in view: MUST be a 1-hand sign (0-32, 38, 41), NEVER a 2-hand phrase!
                    if num_hands >= 2:
                        two_hand_indices = [i for i, c in enumerate(model_classes) if str(c) in ('33', '34', '35', '36', '37', '39', '40') or model_class_labels.get(c, '') in TWO_HAND_PHRASES]
                        if two_hand_indices:
                            best_2h_idx = max(two_hand_indices, key=lambda idx: proba[idx])
                            if str(best_class_key) not in ('33', '34', '35', '36', '37', '39', '40') and predicted_text not in TWO_HAND_PHRASES:
                                best_idx = best_2h_idx
                                best_class_key = model_classes[best_idx]
                                predicted_text = model_class_labels.get(best_class_key, str(best_class_key))
                                confidence = float(proba[best_idx])
                    elif num_hands == 1:
                        one_hand_indices = [i for i, c in enumerate(model_classes) if str(c) not in ('33', '34', '35', '36', '37', '39', '40') and model_class_labels.get(c, '') not in TWO_HAND_PHRASES]
                        if one_hand_indices and (str(best_class_key) in ('33', '34', '35', '36', '37', '39', '40') or predicted_text in TWO_HAND_PHRASES):
                            best_1h_idx = max(one_hand_indices, key=lambda idx: proba[idx])
                            best_idx = best_1h_idx
                            best_class_key = model_classes[best_idx]
                            predicted_text = model_class_labels.get(best_class_key, str(best_class_key))
                            confidence = float(proba[best_idx])

                    # ---------------- Anatomical Disambiguation Guard: G (6), H (7), and Sorry (30) ----------------
                    # 'Sorry' is an ASL closed fist (all 4 fingers curled into palm, index extension < 0.35).
                    # 'G' has the index finger extended horizontally, middle curled (index extension >= 0.50, middle < 0.65).
                    # 'H' has both index and middle fingers extended together (index >= 0.50, middle >= 0.65).
                    if num_hands == 1 and len(feature_vec) >= 26:
                        f = feature_vec
                        # Palm scale: distance between wrist (lm 0) and middle MCP (lm 9)
                        palm_span = np.hypot(f[18] - f[0], f[19] - f[1]) + 1e-6
                        # Index extension: distance between index MCP (lm 5) and index tip (lm 8)
                        idx_ext = np.hypot(f[16] - f[10], f[17] - f[11]) / palm_span
                        # Middle extension: distance between middle MCP (lm 9) and middle tip (lm 12)
                        mid_ext = np.hypot(f[24] - f[18], f[25] - f[19]) / palm_span

                        # If predicted as 'Sorry' or top prediction is Sorry, but index is extended:
                        if predicted_text in ('Sorry', '30') or str(best_class_key) == '30':
                            if idx_ext >= 0.50:
                                if mid_ext >= 0.68 or (idx_ext / (mid_ext + 1e-6) < 1.35):
                                    best_class_key = 7
                                    predicted_text = 'H'
                                    confidence = max(confidence, 0.90)
                                else:
                                    best_class_key = 6
                                    predicted_text = 'G'
                                    confidence = max(confidence, 0.90)

                        # If predicted as 'G' or 'H', ensure finger geometry matches:
                        elif predicted_text in ('G', '6') or str(best_class_key) == '6':
                            if idx_ext < 0.40 and mid_ext < 0.40:
                                best_class_key = 30
                                predicted_text = 'Sorry'
                            elif mid_ext >= 0.70 and mid_ext / (idx_ext + 1e-6) >= 0.75:
                                best_class_key = 7
                                predicted_text = 'H'

                        elif predicted_text in ('H', '7') or str(best_class_key) == '7':
                            if idx_ext < 0.40 and mid_ext < 0.40:
                                best_class_key = 30
                                predicted_text = 'Sorry'
                            elif mid_ext < 0.60:
                                best_class_key = 6
                                predicted_text = 'G'

                        # Single-hand Disambiguation: T (19) fist sign
                        elif predicted_text in ('T', '19') or str(best_class_key) == '19':
                            if idx_ext < 0.52 and mid_ext < 0.52:
                                confidence = max(confidence, 0.90)

                    # ---------------- Dual-Hand Heart Disambiguation Guard: Heart (39) vs C (2) ----------------
                    # In ASL, 'C' is strictly a single-hand letter. In Heart (39), two curved hands meet horizontally
                    # with index fingertips (lm 8) and thumb tips (lm 4) touching/close, forming a symmetric heart.
                    if num_hands >= 2 and detection_result and detection_result.hand_landmarks and len(detection_result.hand_landmarks) >= 2:
                        lms0 = detection_result.hand_landmarks[0]
                        lms1 = detection_result.hand_landmarks[1]
                        d_idx = np.hypot(lms0[8].x - lms1[8].x, lms0[8].y - lms1[8].y)
                        d_th = np.hypot(lms0[4].x - lms1[4].x, lms0[4].y - lms1[4].y)
                        cy0 = float(np.mean([l.y for l in lms0]))
                        cy1 = float(np.mean([l.y for l in lms1]))
                        cx0 = float(np.mean([l.x for l in lms0]))
                        cx1 = float(np.mean([l.x for l in lms1]))
                        dx = abs(cx0 - cx1)
                        dy = abs(cy0 - cy1)

                        is_horizontal = (dx >= dy * 0.80) or (dy < 0.10)
                        is_heart_geom = (d_idx < 0.18 and d_th < 0.18)
                        pred_is_c_or_heart = predicted_text in ('C', '2', 'Heart', '39') or str(best_class_key) in ('2', '39')

                        if is_horizontal and (is_heart_geom or pred_is_c_or_heart):
                            best_class_key = 39
                            predicted_text = 'Heart'
                            confidence = max(confidence, 0.96)

                    # ---------------- Dual-Hand Anatomical Disambiguation Guard: Help (33) and Stop (34) ----------------
                    # In ASL, Help and Stop both feature a flat base hand at the bottom with a secondary hand placed above it.
                    # 'Help' (33) has the top hand as a CLOSED FIST with THUMB UP (fingers curled into palm).
                    # 'Stop' (34) has the top hand as an OPEN FLAT PALM (fingers extended straight, chopping onto palm).
                    if num_hands >= 2 and detection_result and detection_result.hand_landmarks and len(detection_result.hand_landmarks) >= 2:
                        lms0 = detection_result.hand_landmarks[0]
                        lms1 = detection_result.hand_landmarks[1]
                        cy0 = float(np.mean([l.y for l in lms0]))
                        cy1 = float(np.mean([l.y for l in lms1]))
                        cx0 = float(np.mean([l.x for l in lms0]))
                        cx1 = float(np.mean([l.x for l in lms1]))

                        dy = abs(cy0 - cy1)
                        dx = abs(cx0 - cx1)

                        # Top hand has smaller y (higher on screen)
                        top_h = lms0 if cy0 <= cy1 else lms1

                        # Palm span of top hand: distance from wrist (lm 0) to middle MCP (lm 9)
                        top_palm = np.hypot(top_h[9].x - top_h[0].x, top_h[9].y - top_h[0].y) + 1e-6
                        top_idx_ext = np.hypot(top_h[8].x - top_h[5].x, top_h[8].y - top_h[5].y) / top_palm
                        top_mid_ext = np.hypot(top_h[12].x - top_h[9].x, top_h[12].y - top_h[9].y) / top_palm
                        top_ring_ext = np.hypot(top_h[16].x - top_h[13].x, top_h[16].y - top_h[13].y) / top_palm
                        top_pinky_ext = np.hypot(top_h[20].x - top_h[17].x, top_h[20].y - top_h[17].y) / top_palm
                        top_avg_ext = (top_idx_ext + top_mid_ext + top_ring_ext + top_pinky_ext) / 4.0

                        is_stacked = (dy > dx * 1.25) or (dy >= 0.12 and dy > dx)
                        pred_is_help_or_stop = predicted_text in ('Help', 'Stop', '33', '34') or str(best_class_key) in ('33', '34')
                        top_has_help_or_stop = any(str(model_classes[idx]) in ('33', '34') or model_class_labels.get(model_classes[idx], '') in ('Help', 'Stop') for idx in top_indices[:3])

                        if is_stacked and (pred_is_help_or_stop or top_has_help_or_stop or confidence < 0.65 or predicted_text in TWO_HAND_PHRASES):
                            # In Stop: Top hand has open extended flat palm
                            if top_mid_ext >= 0.62 and (top_idx_ext >= 0.52 or top_avg_ext >= 0.58):
                                best_class_key = 34
                                predicted_text = 'Stop'
                                confidence = max(confidence, 0.94)
                            # In Help: Top hand has closed fist with thumb up
                            elif top_mid_ext < 0.62 and (top_idx_ext < 0.62 or top_avg_ext < 0.60):
                                best_class_key = 33
                                predicted_text = 'Help'
                                confidence = max(confidence, 0.94)

                    # ---------------- Unknown Sign Detection ----------------
                    # Margin-aware Unknown Sign detection:
                    # In a 42-class model (uniform random ~2.4%), a dominant winner with >= 0.28 confidence
                    # and clear margin over runner-up (>= 0.08) is a valid sign. Truly ambiguous or random
                    # hand positions (< 0.28 or confidence < 0.38 with margin < 0.08) are classified as 'Unknown Sign'.
                    top1_prob = confidence
                    top2_prob = float(proba[top_indices[1]]) if len(top_indices) > 1 else 0.0
                    prob_margin = top1_prob - top2_prob

                    is_unknown = (confidence < 0.28) or (confidence < 0.38 and prob_margin < 0.08)
                    if is_unknown and (str(best_class_key) in ('19', '0', '18', '13', '12', '4') or predicted_text in ('T', 'A', 'S', 'N', 'M', 'E')):
                        # Check if single-hand fist geometry is present
                        if num_hands == 1 and len(feature_vec) >= 26:
                            f = feature_vec
                            palm_span = np.hypot(f[18] - f[0], f[19] - f[1]) + 1e-6
                            idx_ext = np.hypot(f[16] - f[10], f[17] - f[11]) / palm_span
                            mid_ext = np.hypot(f[24] - f[18], f[25] - f[19]) / palm_span
                            if idx_ext < 0.52 and mid_ext < 0.52 and confidence >= 0.22:
                                is_unknown = False

                    if is_unknown:
                        predicted_text = 'Unknown Sign'
                        category = 'unknown'
                        best_class_key = -1
                    else:
                        if predicted_text in TWO_HAND_PHRASES:
                            category = '2-hand'
                        elif predicted_text in PHRASE_LIST:
                            category = 'phrase'
                        else:
                            category = 'letter'

                    # Rolling temporal consensus filter: smooths out jitter & transient noise
                    with prediction_history_lock:
                        prediction_history.append((predicted_text, best_class_key, confidence, category))
                        hist_texts = [p[0] for p in prediction_history]
                        most_common_text, count = collections.Counter(hist_texts).most_common(1)[0]
                        if count >= 2 and most_common_text != predicted_text:
                            for p in reversed(prediction_history):
                                if p[0] == most_common_text:
                                    predicted_text, best_class_key, confidence, category = p
                                    break

                    for idx in top_indices:
                        class_key = model_classes[idx]
                        lbl = model_class_labels.get(class_key, str(class_key))
                        top3.append({'label': lbl, 'confidence': round(float(proba[idx]), 3)})

                    # Ensure top3 list displays the active corrected sign or Unknown Sign first
                    if predicted_text == 'Unknown Sign':
                        top3 = [{'label': 'Unknown Sign', 'confidence': round(confidence, 3)}] + top3[:2]
                    elif top3 and top3[0]['label'] != predicted_text:
                        item = next((c for c in top3 if c['label'] == predicted_text), None)
                        if item:
                            item['confidence'] = round(confidence, 3)
                            top3 = [item] + [c for c in top3 if c['label'] != predicted_text]
                        else:
                            top3 = [{'label': predicted_text, 'confidence': round(confidence, 3)}] + top3[:2]

                    # Rule: When the next sign is detected, stop host audio immediately
                    if _current_host_sound_sign is not None:
                        if predicted_text != '---' and predicted_text != _current_host_sound_sign and confidence >= 0.35:
                            stop_all_easter_egg_audio()
                except Exception as pred_err:
                    print("Prediction error:", pred_err)

            return {
                'hand_detected': True,
                'hand_count': num_hands,
                'text': predicted_text,
                'confidence': round(confidence, 3),
                'category': category,
                'top3': top3,
                'easter_egg': (predicted_text == _EASTER_EGG_TAG),
                'love_easter_egg': (predicted_text == 'Love'),
                'landmarks': all_norm_landmarks,
                'hands': hands_list,
                'bbox': [x1, y1, x2, y2],
                'timestamp': time.time()
            }

    except Exception as e:
        if not sys.is_finalizing():
            print("analyze_frame error:", e)

    with prediction_history_lock:
        prediction_history.clear()

    return {
        'hand_detected': False,
        'hand_count': 0,
        'text': '---',
        'confidence': 0.0,
        'category': 'none',
        'top3': [],
        'landmarks': [],
        'hands': [],
        'bbox': [],
        'timestamp': time.time()
    }

frame_ready_event = threading.Event()

def open_hardware_camera():
    """Tries DirectShow, default ANY, and MSMF on index 0 and 1 with zero-latency buffer"""
    for backend, index in [
        (cv2.CAP_DSHOW, 0),
        (cv2.CAP_ANY, 0),
        (cv2.CAP_MSMF, 0),
        (cv2.CAP_DSHOW, 1),
        (cv2.CAP_ANY, 1),
    ]:
        try:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    print(f"[CAMERA] Successfully opened index {index} with backend {backend} (30 FPS)")
                    return cap
                cap.release()
        except Exception:
            pass

    return None

class CameraGrabber:
    """
    Dedicated background capture thread that continuously drains frames from the
    hardware webcam (DirectShow / MSMF). By continually polling cap.read(),
    Windows driver buffers never build up a backlog, guaranteeing 0ms latency.
    """
    def __init__(self):
        self.cap = None
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = False
        self.is_capturing = False
        self.fail_count = 0
        self.thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._grab_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def get_latest_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def _grab_loop(self):
        global camera_enabled, server_camera_active
        while self.running and not sys.is_finalizing():
            if not camera_enabled:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self.is_capturing = False
                server_camera_active = False
                time.sleep(0.2)
                continue

            if self.cap is None or not self.cap.isOpened():
                self.cap = open_hardware_camera()
                if self.cap is None or not self.cap.isOpened():
                    self.is_capturing = False
                    server_camera_active = False
                    time.sleep(1.0)
                    continue

            ret, frame = self.cap.read()
            if not ret or frame is None or frame.size == 0:
                self.fail_count += 1
                if self.fail_count > 15:
                    # Self-healing: if camera driver hangs or drops, reset capture object
                    if self.cap is not None:
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                        self.cap = None
                    self.fail_count = 0
                    self.is_capturing = False
                    server_camera_active = False
                time.sleep(0.02)
                continue

            self.fail_count = 0
            self.is_capturing = True
            server_camera_active = True
            with self.lock:
                self.latest_frame = frame

camera_grabber = CameraGrabber()

def server_camera_worker():
    """Background worker for Server Camera mode: reads freshest frame from CameraGrabber,
    runs MediaPipe + classifier, draws HUD, updates MJPEG feed, and emits prediction."""
    global latest_frame_bytes, latest_prediction, camera_enabled, server_camera_active

    camera_grabber.start()
    hand_bone_colors = [(255, 230, 0), (0, 220, 255)]
    last_emit_time = 0.0

    while not sys.is_finalizing():
        try:
            if not camera_enabled:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Camera Paused", (210, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(blank, "Click 'Turn ON' to activate feed", (160, 270),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (148, 163, 184), 1, cv2.LINE_AA)
                ret, buf = cv2.imencode('.jpg', blank, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                if ret:
                    with lock:
                        latest_frame_bytes = buf.tobytes()
                    frame_ready_event.set()
                time.sleep(0.25)
                continue

            raw_frame = camera_grabber.get_latest_frame()
            if raw_frame is None or not camera_grabber.is_capturing:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Hardware Camera Unavailable", (120, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2, cv2.LINE_AA)
                cv2.putText(blank, "Switch to 'Browser Camera' mode above", (135, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
                ret, buf = cv2.imencode('.jpg', blank, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                if ret:
                    with lock:
                        latest_frame_bytes = buf.tobytes()
                    frame_ready_event.set()
                time.sleep(0.5)
                continue

            frame = cv2.flip(raw_frame, 1)
            H, W = frame.shape[:2]

            # Analyze frame
            analysis = analyze_frame(frame)

            with lock:
                latest_prediction.clear()
                latest_prediction.update(analysis)

            # Draw visual landmarks on the OpenCV MJPEG stream
            if analysis['hand_detected']:
                hands = analysis.get('hands', [])
                if not hands and analysis.get('landmarks'):
                    hands = [analysis['landmarks'][:21]]
                    if len(analysis['landmarks']) >= 42:
                        hands.append(analysis['landmarks'][21:42])

                for h_idx, norm_lm in enumerate(hands):
                    b_col = hand_bone_colors[h_idx % len(hand_bone_colors)]
                    # Bones
                    for p1, p2 in HAND_CONNECTIONS:
                        if p1 < len(norm_lm) and p2 < len(norm_lm):
                            pt1 = (int(norm_lm[p1]['x'] * W), int(norm_lm[p1]['y'] * H))
                            pt2 = (int(norm_lm[p2]['x'] * W), int(norm_lm[p2]['y'] * H))
                            cv2.line(frame, pt1, pt2, b_col, 3, cv2.LINE_AA)

                    # Joint dots
                    for lm in norm_lm:
                        cx, cy = int(lm['x'] * W), int(lm['y'] * H)
                        cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)

                # Draw Bounding Box & Label
                bbox = analysis['bbox']
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    if analysis['text'] == 'Unknown Sign':
                        box_col = (100, 116, 139)  # Neutral slate grey for unknown sign
                        label_text = f"Unknown Sign ({int(analysis['confidence']*100)}%)"
                    else:
                        box_col = (0, 255, 120) if analysis.get('hand_count', 1) >= 2 else (56, 189, 248)
                        hand_suffix = " [2-Hands]" if analysis.get('hand_count', 1) >= 2 else ""
                        label_text = f"{analysis['text']} ({int(analysis['confidence']*100)}%){hand_suffix}"
                    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                    ty = max(0, y1 - th - 12)
                    cv2.rectangle(frame, (x1, ty), (x1 + tw + 14, ty + th + 12), box_col, -1)
                    cv2.putText(frame, label_text, (x1 + 6, ty + th + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)

            ret, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
            if ret:
                with lock:
                    latest_frame_bytes = buf.tobytes()
                frame_ready_event.set()

            now = time.time()
            if now - last_emit_time >= 0.045:
                last_emit_time = now
                try:
                    socketio.emit('prediction', analysis, namespace='/')
                except Exception:
                    pass

            time.sleep(0.005)

        except Exception as loop_err:
            time.sleep(0.1)

cam_thread = threading.Thread(target=server_camera_worker, daemon=True)
cam_thread.start()

# ----------------- ROUTES & API -----------------

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/local_image/<path:filename>')
def local_image(filename):
    return send_from_directory('.', filename)

@app.route('/data/audio/<path:filename>')
def serve_audio(filename):
    audio_dir = os.path.join(BASE_DIR, 'data', 'audio')
    return send_from_directory(audio_dir, filename)

@app.route('/api/play_easter_egg', methods=['GET', 'POST'])
def api_play_easter_egg():
    if easter_eggs_enabled:
        play_easter_egg_audio()
    return jsonify({'status': 'ok', 'played': easter_eggs_enabled})

@app.route('/api/play_love_easter_egg', methods=['GET', 'POST'])
def api_play_love_easter_egg():
    if easter_eggs_enabled:
        play_love_easter_egg_audio()
    return jsonify({'status': 'ok', 'played': easter_eggs_enabled})

@app.route('/api/stop_easter_egg_audio', methods=['GET', 'POST'])
def api_stop_easter_egg_audio():
    stop_all_easter_egg_audio()
    return jsonify({'status': 'ok', 'stopped': True})

@app.route('/api/easter_egg/toggle', methods=['POST'])
def api_toggle_easter_egg():
    global easter_eggs_enabled
    data = request.get_json(silent=True) or {}
    if 'enabled' in data:
        easter_eggs_enabled = bool(data['enabled'])
    else:
        easter_eggs_enabled = not easter_eggs_enabled
    if not easter_eggs_enabled:
        stop_all_easter_egg_audio()
    return jsonify({'status': 'ok', 'enabled': easter_eggs_enabled})

@app.route('/api/status', methods=['GET'])
def get_status():
    with lock:
        res = jsonify({
            'status': 'online',
            'model_loaded': model is not None,
            'detector_loaded': detector is not None,
            'classes_count': len(LABELS_DICT),
            'two_hand_classes': list(TWO_HAND_PHRASES),
            'camera_enabled': camera_enabled,
            'server_camera_active': server_camera_active,
            'easter_eggs_enabled': easter_eggs_enabled,
            'latest': latest_prediction
        })
        res.headers.add('Access-Control-Allow-Origin', '*')
        return res

@app.route('/api/prediction', methods=['GET'])
def get_prediction():
    with lock:
        res = jsonify(dict(latest_prediction))
        res.headers.add('Access-Control-Allow-Origin', '*')
        res.headers.add('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        res.headers.add('Pragma', 'no-cache')
        return res

@app.route('/api/predict_frame', methods=['POST'])
def predict_frame():
    """
    Receives base64 image frame from Browser Camera (WebRTC),
    runs MediaPipe + Random Forest classifier, and returns full detection result.
    """
    global latest_prediction
    try:
        data = request.get_json(silent=True) or {}
        image_b64 = data.get('image', '')
        if not image_b64:
            return jsonify({'error': 'No image data'}), 400

        if ',' in image_b64:
            image_b64 = image_b64.split(',', 1)[1]

        img_bytes = base64.b64decode(image_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None or frame.size == 0:
            return jsonify({'error': 'Invalid image format'}), 400

        # Mirror horizontally to match self-view video
        if data.get('mirror', True):
            frame = cv2.flip(frame, 1)

        result = analyze_frame(frame)

        with lock:
            latest_prediction.update(result)

        res = jsonify(result)
        res.headers.add('Access-Control-Allow-Origin', '*')
        return res

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/camera/toggle', methods=['POST'])
def toggle_camera():
    global camera_enabled
    data = request.get_json(silent=True) or {}
    if 'enabled' in data:
        camera_enabled = bool(data['enabled'])
    else:
        camera_enabled = not camera_enabled
    res = jsonify({'enabled': camera_enabled})
    res.headers.add('Access-Control-Allow-Origin', '*')
    return res

@app.route('/api/camera/status', methods=['GET'])
def camera_status():
    res = jsonify({
        'enabled': camera_enabled,
        'server_camera_active': server_camera_active
    })
    res.headers.add('Access-Control-Allow-Origin', '*')
    return res

def speak_native_os(text):
    """Fallback native OS SpeechSynthesizer on Windows host machine"""
    if not text or sys.platform != 'win32':
        return
    def _speak_worker():
        try:
            import subprocess
            clean = "".join(c for c in str(text) if c.isalnum() or c in ' ,.!?')
            ps_cmd = f'Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 0; $s.Speak("{clean}")'
            subprocess.run(["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
        except Exception:
            pass
    threading.Thread(target=_speak_worker, daemon=True).start()

@app.route('/api/speak', methods=['POST'])
def handle_speak():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '')
    if data.get('host', False) and text:
        speak_native_os(text)
    res = jsonify({'status': 'success', 'text': text})
    res.headers.add('Access-Control-Allow-Origin', '*')
    return res

def generate_mjpeg_frames():
    while True:
        frame_ready_event.wait(timeout=0.05)
        frame_ready_event.clear()
        with lock:
            frame_data = latest_frame_bytes
        if frame_data is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')

@app.route('/video_feed')
def video_feed():
    response = Response(generate_mjpeg_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    response.headers['Cache-Control'] = 'no-cache, private'
    response.headers['Pragma'] = 'no-cache'
    return response

@socketio.on('frame')
def handle_socket_frame(data):
    try:
        image_b64 = data.get('image', '')
        if not image_b64:
            return
        if ',' in image_b64:
            image_b64 = image_b64.split(',', 1)[1]
        img_bytes = base64.b64decode(image_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is not None:
            if data.get('mirror', True):
                frame = cv2.flip(frame, 1)
            result = analyze_frame(frame)
            with lock:
                latest_prediction.update(result)
            emit('prediction', result)
    except Exception:
        pass

def get_local_ip():
    """Detects local LAN IPv4 address (e.g., 192.168.x.x) for local network access"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        # Connect to public DNS IP to determine outbound LAN interface (no packet actually sent)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return '127.0.0.1'

_shutting_down = False

def handle_exit(sig=None, frame=None):
    """Gracefully shuts down the camera and server immediately upon Ctrl+C / SIGINT"""
    global _shutting_down, camera_enabled
    if _shutting_down:
        return
    _shutting_down = True
    camera_enabled = False
    print("\n[INFO] Ctrl+C detected. Shutting down Sign2Text Web Server...")
    try:
        if 'camera_grabber' in globals():
            camera_grabber.stop()
    except Exception:
        pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    print("[INFO] Sign2Text Web Server stopped successfully.")
    # Exit process immediately to unblock any stuck socket.accept() or daemon threads
    os._exit(0)

# Register Python signal handlers
signal.signal(signal.SIGINT, handle_exit)
if hasattr(signal, 'SIGTERM'):
    signal.signal(signal.SIGTERM, handle_exit)

# Hook native Windows console control handler to guarantee instant response to Ctrl+C
if sys.platform == 'win32':
    try:
        import ctypes
        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)
        def _win_ctrl_handler(ctrl_type):
            if ctrl_type in (0, 1, 2):  # CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT
                handle_exit()
                return True
            return False

        ctypes.windll.kernel32.SetConsoleCtrlHandler(_win_ctrl_handler, True)
    except Exception:
        pass

if __name__ == '__main__':
    local_ip = get_local_ip()
    port = 5000
    print("==================================================================")
    print("  Sign2Text Web Server Online & Accessible on Local Network")
    print("==================================================================")
    print(f"  • Local Machine:    http://127.0.0.1:{port} or http://localhost:{port}")
    if local_ip != '127.0.0.1':
        print(f"  • Local Network:    http://{local_ip}:{port}")
        print(f"    (Open the link above on your phone, tablet, or another laptop)")
    print(f"  • Architecture:     Dual-Hand Spatial Tracking ({len(LABELS_DICT)} Classes)")
    print("  • Press Ctrl+C anytime to terminate the server")
    print("==================================================================")
    try:
        socketio.run(app, host='0.0.0.0', port=port, debug=False, use_reloader=False, allow_unsafe_werkzeug=True)
    except (KeyboardInterrupt, SystemExit):
        handle_exit()
    finally:
        handle_exit()
