import os
import sys
import pickle
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Ensure MediaPipe HandLandmarker Task model exists
MODEL_TASK_PATH = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
if not os.path.exists(MODEL_TASK_PATH):
    print("Downloading MediaPipe hand tracking model (hand_landmarker.task)...")
    try:
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_TASK_PATH)
        print("Download complete!")
    except Exception as e:
        print("Error downloading hand_landmarker.task:", e)

import time
import base64
import collections
from model_architecture import CNNPatternRecognizer, MultiModelSignRecognizer

_EASTER_EGG_TAG = base64.b64decode(b'RnVjaw==').decode('utf-8')

# 2. Labels Dictionary (42 Classes: 0-41)
LABELS_DICT = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: 'Hello',
    27: 'Done', 28: 'Thank You', 29: 'I Love you', 30: 'Sorry', 31: 'Please',
    32: 'You are welcome.',
    33: 'Help', 34: 'Stop', 35: 'Pain', 36: 'More', 37: 'How', 38: _EASTER_EGG_TAG,
    39: 'Heart', 40: 'Play', 41: 'Love'
}

TWO_HAND_CLASSES = {33, 34, 35, 36, 37, 39, 40}

# 3. Hand Skeleton Connection Topology (21 landmarks, 21 connection pairs)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky finger
    (0, 17)                                # Palm base
]

def open_camera():
    for backend, index in [(cv2.CAP_DSHOW, 0), (cv2.CAP_ANY, 0), (cv2.CAP_DSHOW, 1)]:
        try:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    return cap
                cap.release()
        except Exception:
            pass
    return None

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

_last_egg_audio_time = 0
_last_love_audio_time = 0

def play_easter_egg_audio():
    """
    Plays the hidden fahh.mp3 audio immediately when the Easter egg sign is shown.
    Debounced so it plays smoothly across real-time video frames without stuttering.
    """
    global _last_egg_audio_time
    now = time.time()
    if now - _last_egg_audio_time < 3.0:
        return
    _last_egg_audio_time = now

    audio_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'audio', 'fahh.mp3'))
    if not os.path.exists(audio_path):
        return

    # 1. Native Windows Multimedia API (0ms overhead, asynchronous, background)
    if sys.platform == 'win32':
        try:
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci('close egg_audio_channel', None, 0, None)
            mci(f'open "{audio_path}" type mpegvideo alias egg_audio_channel', None, 0, None)
            mci('play egg_audio_channel from 0', None, 0, None)
            return
        except Exception:
            pass

    # 2. Cross-platform / fallback execution
    try:
        import subprocess
        if sys.platform == 'win32':
            ps_cmd = f'Add-Type -AssemblyName presentationCore; $p = New-Object System.Windows.Media.MediaPlayer; $p.Open([System.Uri]"{audio_path}"); $p.Play(); Start-Sleep -Seconds 2'
            subprocess.Popen(["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def play_love_easter_egg_audio():
    """
    Plays the hidden bku.mp3 audio immediately when the Love sign is shown.
    Debounced so it plays smoothly across real-time video frames without stuttering.
    """
    global _last_love_audio_time
    now = time.time()
    if now - _last_love_audio_time < 3.0:
        return
    _last_love_audio_time = now

    audio_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'audio', 'bku.mp3'))
    if not os.path.exists(audio_path):
        return

    # 1. Native Windows Multimedia API (0ms overhead, asynchronous, background)
    if sys.platform == 'win32':
        try:
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci('close love_audio_channel', None, 0, None)
            mci(f'open "{audio_path}" type mpegvideo alias love_audio_channel', None, 0, None)
            mci('play love_audio_channel from 0', None, 0, None)
            return
        except Exception:
            pass

    # 2. Cross-platform / fallback execution
    try:
        import subprocess
        if sys.platform == 'win32':
            ps_cmd = f'Add-Type -AssemblyName presentationCore; $p = New-Object System.Windows.Media.MediaPlayer; $p.Open([System.Uri]"{audio_path}"); $p.Play(); Start-Sleep -Seconds 3'
            subprocess.Popen(["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

def run_recognition():
    # Load trained Random Forest model
    model_pickle_path = os.path.join(os.path.dirname(__file__), 'model.p')
    if not os.path.exists(model_pickle_path):
        model_pickle_path = './model.p'

    model = None
    expected_dim = 84
    try:
        model_dict = pickle.load(open(model_pickle_path, 'rb'))
        model = model_dict['model']
        if model is not None:
            model.n_jobs = 1
        expected_dim = getattr(model, 'n_features_in_', 84)
        print(f"Sign recognition Random Forest model loaded! (Expected input features: {expected_dim})")
    except Exception as e:
        print("Warning: Could not load model.p:", e)

    # Initialize MediaPipe HandLandmarker Detector with num_hands=2 and high sensitivity
    try:
        base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("MediaPipe Hand Tracking pipeline initialized with 2-hand detection!")
    except Exception as e:
        print("Error initializing HandLandmarker:", e)
        detector = None

    cap = open_camera()
    if cap is None:
        print("\n[ERROR] Could not open webcam. Ensure your camera is connected.")
        return

    window_name = "Sign2Text - Dual-Hand Sign Recognition (Press 'q' to Exit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)

    print("\n------------------------------------------------------------")
    print("Sign2Text Live Dual-Hand Recognition Running!")
    print("Recognizes 1-hand signs (A-Z, Hello, Love, etc.) & 2-hand signs (Help, Stop, Pain, More, How, Heart, Friend, Play).")
    print("Press 'q' or 'ESC' on your keyboard to exit.")
    print("------------------------------------------------------------\n")

    bone_colors = [(255, 230, 0), (0, 220, 255)] # Cyan and Golden bones
    prediction_buffer = collections.deque(maxlen=4)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame = cv2.flip(frame, 1)
            H, W, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            predicted_character = None
            confidence = 0.0
            num_hands = 0

            if detector is not None:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                detection_result = detector.detect(mp_image)

                if detection_result and detection_result.hand_landmarks:
                    num_hands = len(detection_result.hand_landmarks)

                    # 1. Draw Skeleton Lines and Joint Dots for each detected hand
                    for h_idx, landmarks in enumerate(detection_result.hand_landmarks):
                        b_col = bone_colors[h_idx % len(bone_colors)]
                        for p1, p2 in HAND_CONNECTIONS:
                            pt1 = (int(landmarks[p1].x * W), int(landmarks[p1].y * H))
                            pt2 = (int(landmarks[p2].x * W), int(landmarks[p2].y * H))
                            cv2.line(frame, pt1, pt2, b_col, 3, cv2.LINE_AA)

                        for l in landmarks:
                            cx, cy = int(l.x * W), int(l.y * H)
                            cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1, cv2.LINE_AA)
                            cv2.circle(frame, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)

                    # 2. Extract Feature Vector (84 dimensions)
                    feature_vec, num_hands = extract_feature_vector(detection_result.hand_landmarks)

                    # Compute unified Bounding Box across all detected hand landmarks
                    all_x = [l.x for h in detection_result.hand_landmarks for l in h]
                    all_y = [l.y for h in detection_result.hand_landmarks for l in h]
                    bbox = (
                        max(0, int(min(all_x) * W) - 15),
                        max(0, int(min(all_y) * H) - 15),
                        min(W, int(max(all_x) * W) + 15),
                        min(H, int(max(all_y) * H) + 15)
                    )

                    # 3. Predict with Model
                    if model is not None:
                        try:
                            # Adapt vector to model input dimensionality
                            if expected_dim == 84:
                                input_vec = feature_vec
                            else:
                                input_vec = feature_vec[:42]

                            prediction = model.predict([np.asarray(input_vec)])
                            prediction_proba = model.predict_proba([np.asarray(input_vec)])
                            confidence = float(max(prediction_proba[0]))
                            class_key = int(prediction[0])
                            predicted_character = LABELS_DICT.get(class_key, str(class_key))

                            # Enforce Hand-Count Compatibility:
                            # 2 or more hands in view: MUST be a 2-hand sign (33-37, 39-41), NEVER a 1-hand letter like 'C'!
                            if num_hands >= 2:
                                if hasattr(model, 'classes_'):
                                    model_cls = list(model.classes_)
                                    two_hand_indices = [i for i, c in enumerate(model_cls) if int(c) in TWO_HAND_CLASSES]
                                    if two_hand_indices and class_key not in TWO_HAND_CLASSES:
                                        best_2h_idx = max(two_hand_indices, key=lambda idx: prediction_proba[0][idx])
                                        class_key = int(model_cls[best_2h_idx])
                                        predicted_character = LABELS_DICT.get(class_key, str(class_key))
                                        confidence = float(prediction_proba[0][best_2h_idx])
                            elif num_hands == 1:
                                if hasattr(model, 'classes_'):
                                    model_cls = list(model.classes_)
                                    one_hand_indices = [i for i, c in enumerate(model_cls) if int(c) not in TWO_HAND_CLASSES]
                                    if one_hand_indices and class_key in TWO_HAND_CLASSES:
                                        best_1h_idx = max(one_hand_indices, key=lambda idx: prediction_proba[0][idx])
                                        class_key = int(model_cls[best_1h_idx])
                                        predicted_character = LABELS_DICT.get(class_key, str(class_key))
                                        confidence = float(prediction_proba[0][best_1h_idx])

                            # Anatomical Disambiguation Guard: G (6), H (7), and Sorry (30)
                            if num_hands == 1 and len(feature_vec) >= 26:
                                f = feature_vec
                                palm_span = np.hypot(f[18] - f[0], f[19] - f[1]) + 1e-6
                                idx_ext = np.hypot(f[16] - f[10], f[17] - f[11]) / palm_span
                                mid_ext = np.hypot(f[24] - f[18], f[25] - f[19]) / palm_span

                                if predicted_character in ('Sorry', '30') or class_key == 30:
                                    if idx_ext >= 0.50:
                                        if mid_ext >= 0.68 or (idx_ext / (mid_ext + 1e-6) < 1.35):
                                            class_key = 7
                                            predicted_character = 'H'
                                            confidence = max(confidence, 0.90)
                                        else:
                                            class_key = 6
                                            predicted_character = 'G'
                                            confidence = max(confidence, 0.90)
                                elif predicted_character in ('G', '6') or class_key == 6:
                                    if idx_ext < 0.40 and mid_ext < 0.40:
                                        class_key = 30
                                        predicted_character = 'Sorry'
                                    elif mid_ext >= 0.70 and mid_ext / (idx_ext + 1e-6) >= 0.75:
                                        class_key = 7
                                        predicted_character = 'H'
                                elif predicted_character in ('H', '7') or class_key == 7:
                                    if idx_ext < 0.40 and mid_ext < 0.40:
                                        class_key = 30
                                        predicted_character = 'Sorry'
                                    elif mid_ext < 0.60:
                                        class_key = 6
                                        predicted_character = 'G'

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
                                pred_is_c_or_heart = predicted_character in ('C', '2', 'Heart', '39') or class_key in (2, 39)

                                if is_horizontal and (is_heart_geom or pred_is_c_or_heart):
                                    class_key = 39
                                    predicted_character = 'Heart'
                                    confidence = max(confidence, 0.96)

                            # Dual-Hand Anatomical Disambiguation Guard: Help (33) and Stop (34)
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
                                pred_is_help_or_stop = predicted_character in ('Help', 'Stop', '33', '34') or class_key in (33, 34)

                                if is_stacked and (pred_is_help_or_stop or confidence < 0.65 or class_key in TWO_HAND_CLASSES):
                                    # In Stop: Top hand has open extended flat palm
                                    if top_mid_ext >= 0.62 and (top_idx_ext >= 0.52 or top_avg_ext >= 0.58):
                                        class_key = 34
                                        predicted_character = 'Stop'
                                        confidence = max(confidence, 0.94)
                                    # In Help: Top hand has closed fist with thumb up
                                    elif top_mid_ext < 0.62 and (top_idx_ext < 0.62 or top_avg_ext < 0.60):
                                        class_key = 33
                                        predicted_character = 'Help'
                                        confidence = max(confidence, 0.94)

                            # Margin-aware Unknown Sign detection
                            sorted_p = np.sort(prediction_proba[0])[::-1]
                            p1 = float(sorted_p[0])
                            p2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
                            margin = p1 - p2
                            if (confidence < 0.28) or (confidence < 0.38 and margin < 0.08):
                                predicted_character = 'Unknown Sign'
                                class_key = -1

                            # Rolling temporal consensus filter: smooths out jitter & transient noise
                            prediction_buffer.append((class_key, predicted_character, confidence))
                            hist_chars = [p[1] for p in prediction_buffer]
                            most_common_char, count = collections.Counter(hist_chars).most_common(1)[0]
                            if count >= 2 and most_common_char != predicted_character:
                                for p in reversed(prediction_buffer):
                                    if p[1] == most_common_char:
                                        class_key, predicted_character, confidence = p
                                        break

                            # 4. Draw Bounding Box and Result Label
                            x1, y1, x2, y2 = bbox
                            if predicted_character == 'Unknown Sign':
                                box_color = (100, 116, 139)
                                label_str = f"Unknown Sign ({confidence * 100:.1f}%)"
                            elif predicted_character == _EASTER_EGG_TAG:
                                box_color = (0, 0, 255)
                                label_str = f"Fuck ({confidence * 100:.1f}%)"
                                if confidence >= 0.45:
                                    play_easter_egg_audio()
                            elif predicted_character == 'Love':
                                box_color = (255, 105, 180)
                                label_str = f"Love ({confidence * 100:.1f}%)"
                                if confidence >= 0.45:
                                    play_love_easter_egg_audio()
                            else:
                                box_color = (0, 255, 120) if num_hands == 2 else (0, 220, 255)
                                hand_tag = " [2-Hands]" if num_hands >= 2 else ""
                                label_str = f"{predicted_character} ({confidence * 100:.1f}%){hand_tag}"

                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

                            (w, h), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                            top_y = max(0, y1 - h - 14)
                            cv2.rectangle(frame, (x1, top_y), (x1 + w + 14, top_y + h + 12), box_color, -1)
                            cv2.putText(frame, label_str, (x1 + 6, top_y + h + 3),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)

                        except Exception:
                            pass
                else:
                    prediction_buffer.clear()
            else:
                prediction_buffer.clear()

            # Bottom Status Bar
            cv2.rectangle(frame, (0, H - 35), (W, H), (15, 23, 42), -1)
            hands_str = f"Hands in View: {num_hands}" if num_hands > 0 else "Hands in View: 0 (Show hand to camera)"
            cv2.putText(frame, hands_str, (15, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, "Press 'Q' or ESC to Exit", (W - 220, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera hardware released and recognition closed successfully.")

if __name__ == '__main__':
    run_recognition()
