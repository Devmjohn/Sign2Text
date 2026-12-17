import os
import sys

# Ensure torch/lib DLL directory is registered for Windows Python environments
if sys.platform == 'win32':
    _site_torch_lib = os.path.join(os.path.dirname(__file__), 'venv', 'Lib', 'site-packages', 'torch', 'lib')
    if os.path.exists(_site_torch_lib):
        try:
            os.add_dll_directory(_site_torch_lib)
        except Exception:
            pass

import torch
import torch.nn as nn
import numpy as np

class CNNPatternRecognizer(nn.Module):
    """
    Convolutional Neural Network (CNN) Pattern Recognizer for Sign Language Landmarks.
    
    Processes hand landmark geometry (coordinates of 21 single-hand or 42 dual-hand keypoints)
    arranged as 2 channels [X-coords, Y-coords] across topological landmark sequences.
    
    Extracts deep hierarchical spatial patterns, curvature, joint angles, and dual-hand
    orientations into a high-level 64-dimensional pattern representation.
    """
    def __init__(self, num_classes=42, embedding_dim=64):
        super(CNNPatternRecognizer, self).__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        # Input: (Batch, 2 channels, 42 landmarks)
        # Block 1: Low-level joint and segment spatial pattern extraction
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2)  # 42 -> 21
        )

        # Block 2: High-level topological and dual-hand relational pattern extraction
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool1d(1)  # (Batch, 128, 1)
        )

        # Latent Pattern Representation (Embedding Layer)
        self.embedding = nn.Sequential(
            nn.Linear(128, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.25)
        )

        # Pre-training Classifier Head (used during supervised CNN training)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def _prepare_input(self, x):
        """Converts raw 84-dimensional flat vector to (Batch, 2, 42) tensor."""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        elif not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)

        if x.dim() == 1:
            x = x.unsqueeze(0)

        # x is (Batch, 84). Stride x coords (even indices) and y coords (odd indices)
        xs = x[:, 0::2]  # (Batch, 42)
        ys = x[:, 1::2]  # (Batch, 42)
        # Stack to form (Batch, 2, 42)
        x_tensor = torch.stack([xs, ys], dim=1)
        return x_tensor

    def extract_features(self, x, batch_size=2048):
        """
        Extracts 64-dimensional deep pattern embeddings from landmark inputs.
        Batches large inputs to prevent memory allocation spikes.
        Returns a 2D numpy array of shape (Batch, embedding_dim).
        """
        self.eval()
        with torch.no_grad():
            inp = self._prepare_input(x)
            device = next(self.parameters()).device

            n = inp.size(0)
            if n <= batch_size:
                inp = inp.to(device)
                feat = self.conv_block1(inp)
                feat = self.conv_block2(feat)
                feat = feat.view(feat.size(0), -1)
                emb = self.embedding(feat)
                return emb.cpu().numpy()

            embeddings = []
            for i in range(0, n, batch_size):
                b_inp = inp[i:i + batch_size].to(device)
                feat = self.conv_block1(b_inp)
                feat = self.conv_block2(feat)
                feat = feat.view(feat.size(0), -1)
                emb = self.embedding(feat)
                embeddings.append(emb.cpu().numpy())
            return np.vstack(embeddings)

    def forward(self, x):
        """Standard forward pass returning class logits."""
        inp = self._prepare_input(x)
        feat = self.conv_block1(inp)
        feat = self.conv_block2(feat)
        feat = feat.view(feat.size(0), -1)
        emb = self.embedding(feat)
        logits = self.classifier(emb)
        return logits


class MultiModelSignRecognizer:
    """
    Multi-Model Sign Language Recognition System:
    - Stage 1: Convolutional Neural Network (CNN) Pattern Recognizer for deep feature extraction.
    - Stage 2: Random Forest Ensemble as the final multi-class classifier.
    
    Seamlessly drop-in compatible with standard scikit-learn interfaces:
    predict(X), predict_proba(X), classes_, n_features_in_, n_jobs.
    """
    def __init__(self, cnn_model=None, rf_model=None, classes=None, embedding_dim=64, unknown_threshold=0.35):
        self.num_classes = len(classes) if classes is not None else 42
        self.embedding_dim = embedding_dim
        self.unknown_threshold = unknown_threshold
        self.cnn_model = cnn_model if cnn_model is not None else CNNPatternRecognizer(num_classes=self.num_classes, embedding_dim=self.embedding_dim)
        self.rf_model = rf_model
        # Guarantee classes_ strictly follows the internal RF classifier's probability column ordering
        if self.rf_model is not None and hasattr(self.rf_model, 'classes_'):
            self.classes_ = self.rf_model.classes_
        else:
            self.classes_ = np.asarray(classes) if classes is not None else np.array([])
        self.n_features_in_ = 84

    @property
    def n_jobs(self):
        if self.rf_model is not None and hasattr(self.rf_model, 'n_jobs'):
            return self.rf_model.n_jobs
        return 1

    @n_jobs.setter
    def n_jobs(self, val):
        if self.rf_model is not None and hasattr(self.rf_model, 'n_jobs'):
            self.rf_model.n_jobs = val

    @staticmethod
    def normalize_input_landmarks(X_arr):
        """
        Normalizes landmarks by bounding box extent so that scale/distance
        from the camera does not degrade classification accuracy.
        """
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        X_norm = X_arr.copy()
        for i in range(len(X_norm)):
            if np.all(X_norm[i, 42:] == 0):
                s = float(np.max(X_norm[i, :42]))
                if s > 1e-4 and abs(s - 1.0) > 1e-3:
                    X_norm[i, :42] /= s
            else:
                s = float(np.max(X_norm[i]))
                if s > 1e-4 and abs(s - 1.0) > 1e-3:
                    X_norm[i] /= s
        return X_norm

    def transform_features(self, X):
        """
        Fuses CNN pattern recognition embeddings (64 features) with
        scale-normalized geometric landmark features (84 features) -> 148 hybrid features.
        """
        X_arr = np.asarray(X, dtype=np.float32)
        X_norm = self.normalize_input_landmarks(X_arr)

        # Extract deep geometric patterns via CNN
        cnn_feats = self.cnn_model.extract_features(X_norm)
        # Multi-model feature fusion (Deep CNN Latents + Calibrated Coordinate Geometries)
        fused = np.hstack([cnn_feats, X_norm])
        return fused

    def predict(self, X):
        """Multi-model prediction: CNN pattern recognition + Random Forest classifier with Unknown Sign rejection."""
        fused_features = self.transform_features(X)
        proba = self.rf_model.predict_proba(fused_features)
        preds = self.rf_model.predict(fused_features)
        if self.unknown_threshold is not None and self.unknown_threshold > 0:
            result = []
            sorted_p = np.sort(proba, axis=1)[:, ::-1]
            for i, pred in enumerate(preds):
                p1 = sorted_p[i, 0]
                p2 = sorted_p[i, 1] if sorted_p.shape[1] > 1 else 0.0
                margin = p1 - p2
                is_known = (p1 >= self.unknown_threshold) or (p1 >= 0.28 and margin >= 0.08)
                if not is_known:
                    result.append('Unknown Sign')
                else:
                    result.append(pred)
            return np.array(result)
        return preds

    def predict_sign(self, X):
        """Returns (predicted_class_or_unknown, confidence, is_known) for single or batched samples."""
        fused_features = self.transform_features(X)
        proba = self.rf_model.predict_proba(fused_features)
        max_idx = np.argmax(proba, axis=1)
        conf = np.max(proba, axis=1)
        sorted_p = np.sort(proba, axis=1)[:, ::-1]
        res = []
        thresh = self.unknown_threshold if self.unknown_threshold is not None else 0.35
        for i, c in enumerate(conf):
            p1 = sorted_p[i, 0]
            p2 = sorted_p[i, 1] if sorted_p.shape[1] > 1 else 0.0
            margin = p1 - p2
            is_known = bool((p1 >= thresh) or (p1 >= 0.28 and margin >= 0.08))
            best_cls = self.classes_[max_idx[i]] if len(self.classes_) > 0 else '---'
            label = best_cls if is_known else 'Unknown Sign'
            res.append((label, float(c), is_known))
        return res[0] if len(res) == 1 else res

    def predict_proba(self, X):
        """Multi-model probability prediction: CNN pattern recognition + Random Forest classifier."""
        fused_features = self.transform_features(X)
        return self.rf_model.predict_proba(fused_features)

    def __getstate__(self):
        """Custom serialization to preserve PyTorch model state and Random Forest model."""
        state = {
            'num_classes': self.num_classes,
            'embedding_dim': self.embedding_dim,
            'unknown_threshold': self.unknown_threshold,
            'cnn_state_dict': self.cnn_model.state_dict() if self.cnn_model else None,
            'rf_model': self.rf_model,
            'classes_': self.classes_,
            'n_features_in_': self.n_features_in_
        }
        return state

    def __setstate__(self, state):
        """Custom deserialization restoring PyTorch weights and Random Forest classifier."""
        self.num_classes = state.get('num_classes', 42)
        self.embedding_dim = state.get('embedding_dim', 64)
        self.unknown_threshold = state.get('unknown_threshold', 0.35)
        self.cnn_model = CNNPatternRecognizer(num_classes=self.num_classes, embedding_dim=self.embedding_dim)
        if state.get('cnn_state_dict') is not None:
            self.cnn_model.load_state_dict(state['cnn_state_dict'])
        self.cnn_model.eval()
        self.rf_model = state.get('rf_model', None)
        if self.rf_model is not None and hasattr(self.rf_model, 'classes_'):
            self.classes_ = self.rf_model.classes_
        else:
            self.classes_ = state.get('classes_', np.array([]))
        self.n_features_in_ = state.get('n_features_in_', 84)
