import os
import pickle
import urllib.request
import base64
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

DATA_DIR = './data'
MODEL_TASK_PATH = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')

_EASTER_EGG_TAG = base64.b64decode(b'RnVjaw==').decode('utf-8')

LABELS_DICT = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z', 26: 'Hello',
    27: 'Done', 28: 'Thank You', 29: 'I Love you', 30: 'Sorry', 31: 'Please',
    32: 'You are welcome.',
    33: 'Help', 34: 'Stop', 35: 'Pain', 36: 'More', 37: 'How', 38: _EASTER_EGG_TAG,
    39: 'Heart', 40: 'Play', 41: 'Love'
}

def normalize_hand(landmarks):
    """Normalizes 21 hand landmarks relative to their local bounding box (42 floats)."""
    x_ = [l.x for l in landmarks]
    y_ = [l.y for l in landmarks]
    min_x = min(x_)
    min_y = min(y_)
    feats = []
    for l in landmarks:
        feats.append(float(l.x - min_x))
        feats.append(float(l.y - min_y))
    return feats, min_x

def normalize_hand_flipped(landmarks):
    """Mirrors 21 hand landmarks horizontally (1.0 - x) and normalizes (42 floats)."""
    x_flip = [1.0 - l.x for l in landmarks]
    y_ = [l.y for l in landmarks]
    min_x_flip = min(x_flip)
    min_y = min(y_)
    feats = []
    for l in landmarks:
        feats.append(float((1.0 - l.x) - min_x_flip))
        feats.append(float(l.y - min_y))
    return feats

TWO_HAND_CLASSES = {'33', '34', '35', '36', '37', '39', '40'}

def extract_feature_vector(hand_landmarks):
    """
    Extracts an 84-dimensional landmark vector:
    - 1-Hand Sign: [Hand 1 normalized to local origin (42 floats), 42 zeros]
    - 2-Hand Sign: Both hands normalized to combined 2-hand origin (84 floats)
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
    # 2. If separated horizontally (e.g. More, How, Pain, Heart, Friend, Play), sort Left-to-Right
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

def discover_datasets(data_dir):
    """
    Discovers all dataset sources inside data_dir.
    Supports:
      1. Nested multi-person datasets: e.g. data/Data 1/{0..42}, data/Data 2/{0..42}, data/Data 3/{0..42}
      2. Root/flat dataset: e.g. data/{0..42}
    
    Returns:
      dataset_sources: dict mapping dataset_name -> dict(class_id_str -> list of image_paths)
      all_classes: sorted list of all unique class IDs (as strings)
    """
    if not os.path.exists(data_dir):
        return {}, []

    dataset_sources = {}

    # 1. Check if root data_dir directly contains numerical class folders
    root_class_folders = [d for d in os.listdir(data_dir) 
                          if os.path.isdir(os.path.join(data_dir, d)) and d.isdigit()]
    if root_class_folders:
        dataset_sources['Root / Default'] = {}
        for c in root_class_folders:
            c_path = os.path.join(data_dir, c)
            imgs = [os.path.join(c_path, f) for f in os.listdir(c_path) 
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if imgs:
                dataset_sources['Root / Default'][c] = imgs

    # 2. Check subdirectories in data_dir (e.g. 'Data 1', 'Data 2', 'Data 3', 'Person A', etc.)
    for entry in sorted(os.listdir(data_dir)):
        entry_path = os.path.join(data_dir, entry)
        if not os.path.isdir(entry_path) or entry.lower() == 'audio' or entry.startswith('.'):
            continue

        # Check if entry_path contains numerical class folders
        sub_class_folders = [d for d in os.listdir(entry_path)
                             if os.path.isdir(os.path.join(entry_path, d)) and d.isdigit()]
        if sub_class_folders:
            dataset_sources[entry] = {}
            for c in sub_class_folders:
                c_path = os.path.join(entry_path, c)
                imgs = [os.path.join(c_path, f) for f in os.listdir(c_path) 
                        if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                if imgs:
                    dataset_sources[entry][c] = imgs

    # Gather all unique class IDs found across all datasets
    all_classes = set()
    for ds_name, cls_map in dataset_sources.items():
        all_classes.update(cls_map.keys())

    try:
        sorted_classes = sorted(list(all_classes), key=lambda x: int(x))
    except Exception:
        sorted_classes = sorted(list(all_classes))

    return dataset_sources, sorted_classes

def main():
    if not os.path.exists(MODEL_TASK_PATH):
        print("Downloading MediaPipe hand tracking model (hand_landmarker.task)...")
        try:
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            urllib.request.urlretrieve(url, MODEL_TASK_PATH)
            print("Download complete!")
        except Exception as e:
            print("Error downloading hand_landmarker.task:", e)

    try:
        base_options = python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
        # Configure detector with high sensitivity for hands in close proximity
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("MediaPipe HandLandmarker initialized with 2-hand detection support.")
    except Exception as e:
        print("Error initializing HandLandmarker detector:", e)
        detector = None

    dataset_sources, sorted_classes = discover_datasets(DATA_DIR)
    if not dataset_sources or not sorted_classes:
        print(f"Error: No valid dataset folders found in '{DATA_DIR}'.")
        print("Expected structure: data/Data 1/{0..41}, data/Data 2/{0..41}, or data/{0..41}")
        return

    print("\n" + "=" * 68)
    print("       Sign2Text Multi-Person Dataset Extraction Engine")
    print("=" * 68)
    print(f"Detected {len(dataset_sources)} Person / Dataset Source(s):")
    total_raw_images = 0
    for ds_name, cls_map in dataset_sources.items():
        ds_imgs = sum(len(imgs) for imgs in cls_map.values())
        total_raw_images += ds_imgs
        print(f"  * '{ds_name}': {len(cls_map)} classes ({ds_imgs} images)")
    print(f"Total Unique Sign Classes: {len(sorted_classes)}")
    print(f"Total Raw Images Across All Datasets: {total_raw_images}")
    print("Dual-Hand & Single-Hand Feature Architecture (84-dim normalized landmark vectors):")
    print("  - 1-Hand Signs: [Hand 1 (42 floats), 42 zeros] + Mirror Augmentation")
    print("  - 2-Hand Signs: [Slot 1 (42 floats), Slot 2 (42 floats)]")
    print("=" * 68 + "\n")

    data = []
    labels = []
    total_1hand_samples = 0
    total_2hand_samples = 0

    for c_str in sorted_classes:
        c_int = int(c_str) if c_str.isdigit() else c_str
        class_name = LABELS_DICT.get(c_int, f"Class {c_str}")
        is_two_hand_class = c_str in TWO_HAND_CLASSES
        type_str = "2-Hand Sign" if is_two_hand_class else "1-Hand Sign"

        # Collect images for this class across all dataset sources
        class_img_entries = []
        ds_breakdown = {}
        for ds_name, cls_map in dataset_sources.items():
            if c_str in cls_map:
                imgs = cls_map[c_str]
                ds_breakdown[ds_name] = len(imgs)
                for img_p in imgs:
                    class_img_entries.append((ds_name, img_p))

        class_samples_before = len(data)
        one_hand_count = 0
        two_hand_count = 0

        for ds_name, img_path in class_img_entries:
            img = cv2.imread(img_path)
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            if detector is None:
                continue

            results = detector.detect(mp_image)
            if not results or not results.hand_landmarks or len(results.hand_landmarks) == 0:
                continue

            num_detected = len(results.hand_landmarks)

            if is_two_hand_class:
                # ----------------- TWO-HAND SIGN CLASS -----------------
                if num_detected >= 2:
                    vec, _ = extract_feature_vector(results.hand_landmarks)
                    data.append(vec)
                    labels.append(c_str)
                    two_hand_count += 1
            else:
                # ----------------- SINGLE-HAND SIGN CLASS (0-32, 38, 41) -----------------
                lm0 = results.hand_landmarks[0]
                vec, _ = extract_feature_vector([lm0])
                data.append(vec)
                labels.append(c_str)

                # Mirror augmentation for 1-hand sign
                feat0_flip = normalize_hand_flipped(lm0)
                sample_flip = feat0_flip + [0.0] * 42
                data.append(sample_flip)
                labels.append(c_str)

                one_hand_count += 1

        class_samples_added = len(data) - class_samples_before
        total_1hand_samples += one_hand_count
        total_2hand_samples += two_hand_count
        
        breakdown_str = " | ".join([f"{ds}: {cnt}" for ds, cnt in ds_breakdown.items()])
        valid_count = two_hand_count if is_two_hand_class else one_hand_count
        print(f"Class [{c_str:>2}] {class_name:<16} ({type_str}): [{breakdown_str}] -> {valid_count} valid frames -> {class_samples_added} training vectors.")

    with open('data.pickle', 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)

    print(f"\n------------------------------------------------------------")
    print(f"Multi-Dataset Creation Complete!")
    print(f"Person Datasets Processed: {list(dataset_sources.keys())}")
    print(f"Total Raw Images Processed: {total_raw_images}")
    print(f"Total Valid Detections: {total_1hand_samples + total_2hand_samples}")
    print(f"Total Augmented Feature Vectors Saved: {len(data)} (Vector Length: 84 floats)")
    print("Dataset saved to data.pickle successfully.")
    print("------------------------------------------------------------\n")

if __name__ == '__main__':
    main()

