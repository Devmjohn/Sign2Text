import os
import sys
import argparse
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

MODEL_TASK_PATH = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')

import base64
_EASTER_EGG_TAG = base64.b64decode(b'RnVjaw==').decode('utf-8')

labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: 'Hello',
    27: 'Done', 28: 'Thank You', 29: 'I Love you', 30: 'Sorry', 31: 'Please',
    32: 'You are welcome.',
    33: 'Help', 34: 'Stop', 35: 'Pain', 36: 'More', 37: 'How', 38: _EASTER_EGG_TAG,
    39: 'Heart', 40: 'Play', 41: 'Love'
}

number_of_classes = len(labels_dict)
dataset_size = 100

# Explicit set of signs typically performed with two hands
TWO_HAND_CLASSES = {33, 34, 35, 36, 37, 39, 40}

# Hand Skeleton Connection Topology (21 landmarks)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky finger
    (0, 17)                                # Palm base
]

def init_hand_detector():
    """Initializes MediaPipe HandLandmarker with 2-hand detection capability."""
    if not os.path.exists(MODEL_TASK_PATH):
        print("MediaPipe model file hand_landmarker.task not found at:", MODEL_TASK_PATH)
        return None
    try:
        base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35
        )
        return vision.HandLandmarker.create_from_options(options)
    except Exception as e:
        print("Warning: Could not initialize HandLandmarker for collection overlay:", e)
        return None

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

def draw_skeletons(frame, detection_result):
    """Draws skeleton lines and joint dots for both hands on the display frame."""
    if not detection_result or not detection_result.hand_landmarks:
        return 0

    H, W, _ = frame.shape
    num_hands = len(detection_result.hand_landmarks)

    colors = [
        ((255, 230, 0), (0, 0, 255)),   # Hand 1: Cyan/Yellow bones, Red joints
        ((0, 220, 255), (255, 0, 128))   # Hand 2: Golden bones, Magenta joints
    ]

    for idx, landmarks in enumerate(detection_result.hand_landmarks):
        bone_color, joint_color = colors[idx % len(colors)]

        # 1. Bones
        for p1, p2 in HAND_CONNECTIONS:
            pt1 = (int(landmarks[p1].x * W), int(landmarks[p1].y * H))
            pt2 = (int(landmarks[p2].x * W), int(landmarks[p2].y * H))
            cv2.line(frame, pt1, pt2, bone_color, 2, cv2.LINE_AA)

        # 2. Joint Nodes
        for l in landmarks:
            cx, cy = int(l.x * W), int(l.y * H)
            cv2.circle(frame, (cx, cy), 5, joint_color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 6, (255, 255, 255), 1, cv2.LINE_AA)

    return num_hands

def main():
    parser = argparse.ArgumentParser(description="Sign2Text 1-Hand & 2-Hand Dataset Collector")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset/Person folder name inside data/ (e.g. 'Data 1', 'Data 2', 'Data 3')")
    parser.add_argument("--class_id", type=int, help=f"Specific class ID to capture (0-{number_of_classes - 1})", default=None)
    parser.add_argument("--new_only", action="store_true", help="Capture only new classes (33 to 42: Help, Stop, Pain, More, How, Heart, Friend, Play, Love)")
    args, _ = parser.parse_known_args()

    # Determine target dataset/person folder inside ./data
    dataset_name = args.dataset
    if not dataset_name:
        existing = [d for d in os.listdir(DATA_DIR) 
                    if os.path.isdir(os.path.join(DATA_DIR, d)) and d.lower() != 'audio' and not d.startswith('.')]
        print("\n============================================================")
        print("            Dataset / Person Folder Selection")
        print("============================================================")
        if existing:
            print(f"Existing person datasets: {existing}")
            default_ds = existing[-1]
        else:
            default_ds = "Data 1"
        try:
            user_ds = input(f"Enter dataset folder name (e.g. 'Data 1', 'Data 2', 'Data 3') [default: '{default_ds}']: ").strip()
            dataset_name = user_ds if user_ds else default_ds
        except (EOFError, KeyboardInterrupt):
            dataset_name = default_ds

    dataset_root = os.path.join(DATA_DIR, dataset_name)
    if not os.path.exists(dataset_root):
        os.makedirs(dataset_root)
    print(f">> Saving collected images into person dataset: '{dataset_root}'\n")

    if args.new_only:
        target_classes = list(range(33, number_of_classes))
    elif args.class_id is not None and 0 <= args.class_id < number_of_classes:
        target_classes = [args.class_id]
    else:
        print("\n============================================================")
        print("       Sign2Text Dataset Image Collector (1-Hand & 2-Hand)")
        print("============================================================")
        print("Available Classes:")
        print("--- Alphabet (Single Hand) ---")
        for k in range(26):
            print(f"  [{k:2d}] {labels_dict[k]}", end="\t")
            if (k + 1) % 5 == 0:
                print()
        print("\n--- Gestures & Phrases (Single Hand) ---")
        for k in range(26, 33):
            print(f"  [{k:2d}] {labels_dict[k]}")
        print(f"  [38] Fun (Easter Egg)")
        print(f"  [42] Love (1 Hand)")

        print("\n--- Dual-Hand Supported Signs (2 Hands Required) ---")
        for k in sorted(TWO_HAND_CLASSES):
            print(f"  [{k:2d}] {labels_dict[k]} (Dual/Two-Hand Supported)")
        print("============================================================")
        print("Options:")
        print("  - Enter specific Class ID (e.g. 38 for 'Fun', 39 for 'Heart', 40 for 'Friend', 41 for 'Play', 42 for 'Love')")
        print(f"  - Type 'new' to collect only the {number_of_classes - 33} new classes (33-{number_of_classes - 1})")
        print(f"  - Press ENTER to capture ALL classes (0-{number_of_classes - 1})")
        print("============================================================")

        try:
            choice = input("\nEnter selection: ").strip().lower()
            if choice == 'new':
                target_classes = list(range(33, number_of_classes))
            elif choice.isdigit() and 0 <= int(choice) < number_of_classes:
                target_classes = [int(choice)]
            else:
                target_classes = list(range(number_of_classes))
        except (EOFError, KeyboardInterrupt):
            target_classes = list(range(number_of_classes))

    detector = init_hand_detector()
    cap = open_camera()
    if cap is None:
        print("\n[ERROR] Could not open camera device. Ensure camera is connected.")
        return

    window_name = 'Sign2Text Dual-Hand Data Collector'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 680)

    print("\n------------------------------------------------------------")
    print(f"Starting Data Collector for {len(target_classes)} class(es) into '{dataset_name}'...")
    print("Press 'Q' when hands are properly positioned to record 100 images.")
    print("Press 'ESC' anytime to quit collection.")
    print("------------------------------------------------------------\n")

    try:
        for j in target_classes:
            class_name = labels_dict.get(j, str(j))
            is_two_hand = j in TWO_HAND_CLASSES
            req_hands = 2 if is_two_hand else 1

            class_dir = os.path.join(DATA_DIR, dataset_name, str(j))
            if not os.path.exists(class_dir):
                os.makedirs(class_dir)

            print(f"\n>>> Preparing Class {j}: '{class_name}' ({'2-HAND SIGN' if is_two_hand else '1-HAND SIGN'})")

            # ----------------- PHASE 1: READY / POSITIONING -----------------
            ready = False
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                frame = cv2.flip(frame, 1)
                disp_frame = frame.copy()
                H, W, _ = disp_frame.shape

                # MediaPipe Landmark Detection
                detected_hands = 0
                if detector is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    results = detector.detect(mp_image)
                    detected_hands = draw_skeletons(disp_frame, results)

                # Header UI banner
                cv2.rectangle(disp_frame, (0, 0), (W, 75), (15, 23, 42), -1)
                cv2.line(disp_frame, (0, 75), (W, 75), (56, 189, 248), 2)

                sign_type_tag = "[2-HAND SIGN]" if is_two_hand else "[1-HAND SIGN]"
                cv2.putText(disp_frame, f"Class {j}: {class_name} {sign_type_tag}", (20, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

                # Hand verification status pill
                if detected_hands >= req_hands:
                    status_text = f"Hands Detected: {detected_hands}/{req_hands} [READY] - Press 'Q' to Record"
                    status_color = (0, 255, 120) # Bright green
                elif detected_hands > 0:
                    status_text = f"Hands Detected: {detected_hands}/{req_hands} [Place second hand in frame]"
                    status_color = (0, 180, 255) # Amber/Orange
                else:
                    status_text = f"Hands Detected: 0/{req_hands} [Place hand(s) in view]"
                    status_color = (0, 80, 255)  # Red

                cv2.putText(disp_frame, status_text, (20, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)

                # Bottom control hint
                cv2.rectangle(disp_frame, (0, H - 35), (W, H), (10, 15, 30), -1)
                cv2.putText(disp_frame, "Press 'Q' to Start 100-Frame Recording  |  Press 'ESC' to Cancel",
                            (20, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

                cv2.imshow(window_name, disp_frame)
                key = cv2.waitKey(20) & 0xFF
                if key == ord('q'):
                    ready = True
                    break
                elif key == 27:
                    break

            if not ready:
                print("Collection stopped by user.")
                break

            # ----------------- PHASE 2: RECORDING (100 IMAGES) -----------------
            counter = 0
            while counter < dataset_size:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                frame = cv2.flip(frame, 1)
                disp_frame = frame.copy()
                H, W, _ = disp_frame.shape

                # Run tracker on preview to show feedback during capture
                detected_hands = 0
                if detector is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    results = detector.detect(mp_image)
                    detected_hands = draw_skeletons(disp_frame, results)

                # Top recording banner
                cv2.rectangle(disp_frame, (0, 0), (W, 75), (30, 15, 15), -1)
                cv2.line(disp_frame, (0, 75), (W, 75), (0, 0, 255), 2)

                # Pulsing red recording dot
                cv2.circle(disp_frame, (30, 36), 10, (0, 0, 255), -1)
                cv2.putText(disp_frame, f"RECORDING Class {j}: {class_name} ({counter + 1}/{dataset_size})",
                            (50, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)

                # Progress bar
                bar_w = int((counter + 1) / dataset_size * (W - 40))
                cv2.rectangle(disp_frame, (20, 56), (20 + bar_w, 66), (0, 255, 0), -1)

                cv2.imshow(window_name, disp_frame)
                cv2.waitKey(25)

                # Save clean raw frame (unannotated) to disk
                img_path = os.path.join(class_dir, f'{counter}.jpg')
                cv2.imwrite(img_path, frame)
                counter += 1

            print(f"[SUCCESS] Saved {counter} images for Class {j} ({class_name}) into '{class_dir}'.")
            time.sleep(0.5)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nCamera released and data collector closed successfully.")

if __name__ == '__main__':
    main()
