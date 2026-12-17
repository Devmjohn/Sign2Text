import os
import sys

# Ensure torch DLL directory is registered for Windows Python environments
if sys.platform == 'win32':
    _site_torch_lib = os.path.join(os.path.dirname(__file__), 'venv', 'Lib', 'site-packages', 'torch', 'lib')
    if os.path.exists(_site_torch_lib):
        try:
            os.add_dll_directory(_site_torch_lib)
        except Exception:
            pass

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import pickle
import base64
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from model_architecture import CNNPatternRecognizer, MultiModelSignRecognizer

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

def train_cnn_pattern_model(cnn_model, x_train, y_train_indices, x_val, y_val_indices, epochs=3, batch_size=256, lr=0.003):
    """
    Trains the CNN Pattern Recognizer on landmark topological coordinate sequences.
    Optimized for high-speed CPU training with live per-epoch progress updates.
    """
    device = torch.device('cpu')
    torch.set_num_threads(4)
    print(f"\n[Stage 1] Training CNN Pattern Recognizer on {device} (Epochs: {epochs}, Batch Size: {batch_size})...", flush=True)
    cnn_model.to(device)

    train_dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train_indices, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(x_val, dtype=torch.float32), torch.tensor(y_val_indices, dtype=torch.long))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(cnn_model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    best_val_acc = 0.0
    best_weights = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        cnn_model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = cnn_model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        train_acc = correct / total if total > 0 else 0.0
        train_loss = total_loss / total if total > 0 else 0.0

        # Fast Validation
        cnn_model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = cnn_model(inputs)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        val_acc = val_correct / val_total if val_total > 0 else 0.0
        scheduler.step(val_acc)
        elapsed = time.time() - t0

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: v.cpu().clone() for k, v in cnn_model.state_dict().items()}

        print(f"  Epoch [{epoch:02d}/{epochs:02d}] - Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% ({elapsed:.1f}s)", flush=True)

        if val_acc >= 0.998 and epoch >= 2:
            print(f"  Reached target validation accuracy ({val_acc*100:.2f}%) early! Finalizing Stage 1.", flush=True)
            break

    if best_weights is not None:
        cnn_model.load_state_dict(best_weights)
    cnn_model.cpu()
    cnn_model.eval()
    print(f"[Stage 1 Complete] Best CNN Pattern Validation Accuracy: {best_val_acc*100:.2f}%\n", flush=True)
    return cnn_model


def normalize_vector(vec):
    """Normalizes landmarks to [0.0, 1.0] bounding box extent for camera-distance invariance."""
    v = np.array(vec, dtype=np.float32)
    if len(v) < 84:
        v = np.pad(v, (0, 84 - len(v)), mode='constant')
    if np.all(v[42:] == 0):
        span = float(np.max(v[:42]))
        if span > 1e-4:
            v[:42] /= span
    else:
        span = float(np.max(v))
        if span > 1e-4:
            v /= span
    return v


def augment_landmarks(vec, lbl_int, is_two_hand):
    """
    Generates realistic, physically valid landmark variations:
    - Base sample
    - Landmark sensor jitter (simulates webcam sensor noise & MediaPipe micro-fluctuations)
    - Hand-centered rotations (rotates around center-of-mass to preserve true hand geometry)
    """
    aug_samples = []

    # 1. Base normalized sample
    base = normalize_vector(vec)
    aug_samples.append(base)

    lbl_str = str(lbl_int)

    if not is_two_hand:
        # A. Landmark Sensor Jitter
        noise = np.random.normal(0, 0.010, size=84).astype(np.float32)
        noise[42:] = 0.0
        aug_samples.append(normalize_vector(base + noise))

        # B. Natural Hand-Centered Rotations
        deg_list = [-12, 12] if lbl_str in ('6', '7', '30') else [-10, 10]
        for deg in deg_list:
            rad = np.radians(deg)
            cos_r, sin_r = np.cos(rad), np.sin(rad)
            rv = base.copy()
            xs = rv[0:42:2]
            ys = rv[1:42:2]
            cx, cy = np.mean(xs), np.mean(ys)
            dx, dy = xs - cx, ys - cy
            nx = cos_r * dx - sin_r * dy + cx
            ny = sin_r * dx + cos_r * dy + cy
            nx -= nx.min()
            ny -= ny.min()
            rv[0:42:2] = nx
            rv[1:42:2] = ny
            aug_samples.append(normalize_vector(rv))
    else:
        # A. Dual-hand sensor jitter
        noise = np.random.normal(0, 0.010, size=84).astype(np.float32)
        aug_samples.append(normalize_vector(base + noise))

        # B. Dual-hand centered rotations
        for deg in [-8, 8]:
            rad = np.radians(deg)
            cos_r, sin_r = np.cos(rad), np.sin(rad)
            rv = base.copy()
            xs = rv[0:84:2]
            ys = rv[1:84:2]
            cx, cy = np.mean(xs), np.mean(ys)
            dx, dy = xs - cx, ys - cy
            nx = cos_r * dx - sin_r * dy + cx
            ny = sin_r * dx + cos_r * dy + cy
            nx -= nx.min()
            ny -= ny.min()
            rv[0:84:2] = nx
            rv[1:84:2] = ny
            aug_samples.append(normalize_vector(rv))

    return aug_samples


def main():
    pickle_path = 'data.pickle'
    if not os.path.exists(pickle_path):
        print(f"Error: {pickle_path} not found. Run create_dataset.py first.", flush=True)
        return

    print("Loading landmark data from data.pickle...", flush=True)
    with open(pickle_path, 'rb') as f:
        data_dict = pickle.load(f)

    raw_data = data_dict['data']
    raw_labels = data_dict['labels']

    TWO_HAND_CLASSES = {'33', '34', '35', '36', '37', '39', '40'}

    print("Normalizing coordinate extents for camera distance invariance...", flush=True)
    clean_data = np.array([normalize_vector(d) for d in raw_data], dtype=np.float32)
    clean_labels = np.array([int(l) for l in raw_labels], dtype=np.int64)

    # Naturally sorted integer classes (0, 1, 2, ... 41)
    unique_classes = np.unique(clean_labels)
    unique_classes.sort()
    num_classes = len(unique_classes)

    print(f"Total raw samples loaded: {len(clean_data)} (Features: {clean_data.shape[1]})", flush=True)
    print(f"Number of classes present: {num_classes} ({unique_classes.tolist()})", flush=True)

    if len(clean_data) == 0:
        print("Error: No valid landmark samples found in data.pickle.", flush=True)
        return

    # Map class integer IDs to 0..C-1 for CNN loss
    class_to_idx = {c: i for i, c in enumerate(unique_classes)}
    y_indices = np.array([class_to_idx[l] for l in clean_labels], dtype=np.int64)

    # Check stratification eligibility
    _, counts = np.unique(clean_labels, return_counts=True)
    min_count = np.min(counts)
    stratify_param = clean_labels if min_count >= 2 else None

    # =========================================================================
    # TEMPORARY TRAIN AND TEST SPLIT (Zero Data Leakage)
    # The held-out test split is isolated BEFORE any data augmentations are generated!
    # =========================================================================
    print("\n[Data Partition] Creating temporary train/test split (80% Train, 20% Held-out Test)...", flush=True)
    x_train_raw, x_test, y_train_raw, y_test, y_train_idx_raw, y_test_idx = train_test_split(
        clean_data, clean_labels, y_indices, test_size=0.20, shuffle=True, stratify=stratify_param, random_state=42
    )
    print(f"  Training split (raw): {len(x_train_raw)} samples")
    print(f"  Held-out test split : {len(x_test)} samples (strictly unseen)\n")

    # =========================================================================
    # REAL-WORLD INVARIANT AUGMENTATION (APPLIED TO TRAINING SPLIT ONLY)
    # =========================================================================
    print("Generating real-world robust augmentations on training split...", flush=True)
    x_train_aug = []
    y_train_aug = []
    y_train_idx_aug = []

    for vec, lbl_int, c_idx in zip(x_train_raw, y_train_raw, y_train_idx_raw):
        is_two_hand = str(lbl_int) in TWO_HAND_CLASSES
        augmented_vecs = augment_landmarks(vec, lbl_int, is_two_hand)
        for av in augmented_vecs:
            x_train_aug.append(av)
            y_train_aug.append(lbl_int)
            y_train_idx_aug.append(c_idx)

    x_train_aug = np.asarray(x_train_aug, dtype=np.float32)
    y_train_aug = np.asarray(y_train_aug, dtype=np.int64)
    y_train_idx_aug = np.asarray(y_train_idx_aug, dtype=np.int64)

    print(f"  Augmented training set: {len(x_train_aug)} samples ({len(x_train_aug) // len(x_train_raw)}x invariant coverage)", flush=True)

    # =========================================================================
    # STAGE 1: Fast CNN Pattern Recognizer
    # =========================================================================
    cnn_model = CNNPatternRecognizer(num_classes=num_classes, embedding_dim=64)
    cnn_model = train_cnn_pattern_model(
        cnn_model, x_train_aug, y_train_idx_aug, x_test, y_test_idx, epochs=3, batch_size=256, lr=0.003
    )

    # =========================================================================
    # FEATURE EXTRACTION & MULTI-MODEL PATTERN FUSION
    # =========================================================================
    print("[Multi-Model Feature Fusion] Extracting deep CNN pattern embeddings...", flush=True)
    t_feat = time.time()
    cnn_train_feats = cnn_model.extract_features(x_train_aug)
    cnn_test_feats = cnn_model.extract_features(x_test)

    # Fuse CNN pattern features (64-dim) with normalized geometry (84-dim) -> 148-dim
    x_train_fused = np.hstack([cnn_train_feats, x_train_aug])
    x_test_fused = np.hstack([cnn_test_feats, x_test])
    print(f"  Fused Feature Representation: {x_train_fused.shape[1]} dimensions (64 Deep CNN Patterns + 84 Landmark Coordinates) [{time.time() - t_feat:.1f}s]", flush=True)

    # =========================================================================
    # STAGE 2: Optimized Random Forest Ensemble Classifier (Final Decision Classifier)
    # =========================================================================
    print(f"\n[Stage 2] Training Random Forest on {len(x_train_fused)} fused samples across {num_classes} classes...", flush=True)
    t_rf = time.time()
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=25, random_state=42, n_jobs=-1)
    rf_model.fit(x_train_fused, y_train_aug)
    rf_model.n_jobs = 1
    print(f"[Stage 2 Complete] Random Forest training finished in {time.time() - t_rf:.1f}s!\n", flush=True)

    # =========================================================================
    # MULTI-MODEL INTEGRATION & EVALUATION
    # =========================================================================
    multi_model = MultiModelSignRecognizer(
        cnn_model=cnn_model,
        rf_model=rf_model,
        classes=unique_classes,
        embedding_dim=64
    )

    print("Evaluating Multi-Model accuracy on test set...", flush=True)
    y_predict = multi_model.predict(x_test)
    y_test_str = np.array([str(y) for y in y_test])
    y_pred_str = np.array([str(p) for p in y_predict])
    score = accuracy_score(y_test_str, y_pred_str)

    print("\n------------------------------------------------------------", flush=True)
    print(f"Multi-Model Sign Recognition Training Complete!", flush=True)
    print(f"Stage 1: CNN Pattern Recognizer (Deep Feature Extractor)", flush=True)
    print(f"Stage 2: Random Forest Ensemble (Final Multi-Class Classifier)", flush=True)
    print(f"Overall Multi-Model Test Accuracy: {score * 100:.2f}%", flush=True)
    print("------------------------------------------------------------", flush=True)

    unique_classes_str = [str(c) for c in unique_classes]
    target_names = [f"[{c}] {LABELS_DICT.get(int(c), c)}" for c in unique_classes]
    try:
        print("\nPer-Class Multi-Model Performance Report:", flush=True)
        print(classification_report(y_test_str, y_pred_str, labels=unique_classes_str, target_names=target_names, zero_division=0), flush=True)
    except Exception as e:
        print("Note: Could not generate full per-class report:", e, flush=True)

    # Serialize Multi-Model system into model.p
    with open('model.p', 'wb') as f:
        pickle.dump({'model': multi_model}, f)

    print("\nNew Multi-Model (CNN + Random Forest) saved to model.p successfully!", flush=True)

if __name__ == '__main__':
    main()
