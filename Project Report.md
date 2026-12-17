# Sign2Text - Real-Time Sign Language AI Translation Studio

Made by **Dev M John**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](#)
[![Flask 3.0+](https://img.shields.io/badge/Flask-3.0%2B-lightgrey.svg?logo=flask)](#)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-HandLandmarker-orange.svg?logo=google)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-1D--CNN-EE4C2C.svg?logo=pytorch&logoColor=white)](#)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RandomForest-F7931E.svg?logo=scikit-learn&logoColor=white)](#)
[![Accuracy: 99.95%](https://img.shields.io/badge/Test%20Accuracy-99.95%25-brightgreen.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#)

---

## 🌟 Executive Overview

**Sign2Text** is an end-to-end Computer Vision and Machine Learning translation suite capable of identifying **42 discrete American Sign Language (ASL) classes** (indices `0` through `41`). It converts both single-hand fingerspelling and dual-hand conversational phrases into synchronized text and natural spoken audio.

The system is built upon a unified **84-dimensional spatial landmark architecture** powered by Google MediaPipe Tasks Vision and a **Two-Stage Multi-Model AI pipeline**:
1. **Stage 1 (Deep 1D-CNN Topological Pattern Recognizer)**: Extracts 64-dimensional latent topological joint embeddings invariant to hand rotation, scale, and sensor jitter.
2. **Stage 2 (Random Forest Decision Ensemble)**: Combines deep CNN latents with calibrated coordinate geometries into a **148-dimensional fused feature representation**, evaluated on strictly held-out test data with **99.95% test accuracy**.

Sign2Text operates across two production-ready environments:
- **Interactive Web Translation Studio**: A decoupled web platform with Light and Dark modes (HTML5 markup, modular CSS3 styles, and modular ES6+ JavaScript), real-time WebRTC camera processing, full-duplex WebSockets, Canvas 60 FPS skeleton overlays, auto-commit steady-hold meters, and native Web Speech API vocalization.
- **Standalone Desktop Application**: An OpenCV GUI program with real-time HUD overlays, bounding boxes, and top-3 prediction confidence distributions.

---

## 📑 Table of Contents
- [Complete Tech Stack](#-complete-tech-stack)
- [Project Directory & File Architecture](#-project-directory--file-architecture)
- [Multi-Person Dataset Architecture](#-multi-person-dataset-architecture)
- [Supported Sign Taxonomy (42 Classes)](#-supported-sign-taxonomy-42-classes)
- [Mathematical Formulations & Feature Engineering](#-mathematical-formulations--feature-engineering)
  - [1. 21-Joint Hand Landmark Topology](#1-21-joint-hand-landmark-topology)
  - [2. Single-Hand Coordinate Normalization (42 Floats)](#2-single-hand-coordinate-normalization-42-floats)
  - [3. Dual-Hand Spatial Slot Assignment (84 Floats)](#3-dual-hand-spatial-slot-assignment-84-floats)
  - [4. Margin-Aware Unknown Sign Detection](#4-margin-aware-unknown-sign-detection)
  - [5. Anatomical Disambiguation Guards](#5-anatomical-disambiguation-guards)
- [Multi-Model AI Architecture (CNN + Random Forest)](#-multi-model-ai-architecture-cnn--random-forest)
  - [Stage 1: Deep 1D-CNN Pattern Recognizer](#stage-1-deep-1d-cnn-pattern-recognizer)
  - [Stage 2: Random Forest Ensemble Decision Classifier](#stage-2-random-forest-ensemble-decision-classifier)
- [Experimental Results & Evaluation](#-experimental-results--evaluation)
  - [Training & Validation Convergence](#training--validation-convergence)
  - [Held-Out Test Set Performance (6,100 Samples)](#held-out-test-set-performance-6100-samples)
  - [Per-Class Metrics Table](#per-class-metrics-table)
- [Codebase File-by-File Technical Breakdown](#-codebase-file-by-file-technical-breakdown)
  - [`app.py`](#apppy)
  - [`model_architecture.py`](#model_architecturepy)
  - [`train_classifier.py`](#train_classifierpy)
  - [`create_dataset.py`](#create_datasetpy)
  - [`collect_imgs.py`](#collect_imgspy)
  - [`inference_classifier.py`](#inference_classifierpy)
  - [`templates/index.html`](#templatesindexhtml)
  - [`static/css/style.css`](#staticcssstylecss)
  - [`static/js/main.js`](#staticjsmainjs)
- [Web Studio User Interface Architecture](#-web-studio-user-interface-architecture)
- [Installation & Getting Started](#-installation--getting-started)
- [Dataset Collection & Retraining Workflow](#-dataset-collection--retraining-workflow)
- [REST API & WebSocket Reference](#-rest-api--websocket-reference)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 🛠️ Complete Tech Stack

| Layer | Technology | Version | Purpose in System |
| :--- | :--- | :--- | :--- |
| **Vision & Tracking** | Google MediaPipe Tasks Vision | `>= 0.10.x` (`hand_landmarker.task`) | 2-hand detection; 21 3D spatial landmarks per hand |
| **Deep Learning** | PyTorch | `>= 2.0.x` | 1D-CNN topological pattern extractor (64-D embedding) |
| **Ensemble Learning** | Scikit-Learn | `>= 1.3.x` | 100-tree Random Forest classifier on 148-D fused space |
| **Numeric Processing** | NumPy | `>= 1.24.x` | Landmark vectorization, spatial transforms, rotations |
| **Image Processing** | OpenCV | `>= 4.8.x` | BGR/RGB transforms, DirectShow/MSMF capture, MJPEG stream |
| **Web Server** | Flask & Werkzeug | `>= 3.0.x` | RESTful API endpoints, static assets, multi-part streams |
| **Real-Time Duplex** | Flask-SocketIO | `>= 5.3.x` | Low-latency WebRTC frame upload and prediction broadcast |
| **Client UI** | HTML5 / CSS3 / ES6+ | Bootstrap 5.3, FontAwesome 6 | Decoupled UI, 60 FPS HTML5 Canvas skeleton renderer |
| **Audio Synthesis** | Web Speech API | Native `SpeechSynthesis` | Sentence and word speech synthesis with voice selection |
| **Chime Synthesis** | Web Audio API | Native `AudioContext` | Dual-tone sine wave chimes for auto-append confirmations |

---

## 📂 Project Directory & File Architecture

```plaintext
sign2text/
├── app.py                              # Flask + SocketIO web server, streaming pipeline & REST APIs
├── model_architecture.py               # Deep 1D-CNN & MultiModelSignRecognizer hybrid architectures
├── train_classifier.py                 # Multi-person training, invariant augmentation & model evaluation
├── create_dataset.py                   # Multi-dataset auto-discovery, 84-D vectorization & data.pickle serialization
├── collect_imgs.py                     # Multi-person camera dataset capture utility with landmark HUD
├── inference_classifier.py             # Standalone desktop OpenCV GUI translation program with HUD
│
├── data/                               # Multi-contributor image datasets
│   ├── Data 1/                         # Contributor 1 (Classes 0 to 41, 100 images each = 4,200 images)
│   ├── Data 2/                         # Contributor 2 (Classes 0 to 41, 100 images each = 4,200 images)
│   ├── Data 3/                         # Contributor 3 (Classes 0 to 41, 100 images each = 4,200 images)
│   ├── Data 4/                         # Contributor 4 (Classes 0 to 41, 100 images each = 4,200 images)
│   └── audio/                          # System audio notification assets
│
├── static/                             # Decoupled web client assets
│   ├── css/
│   │   └── style.css                   # Responsive styles, glassmorphic themes, reticle animations
│   └── js/
│       └── main.js                     # WebRTC camera worker, WebSocket duplex, TTS engine, Canvas overlays
│
├── templates/
│   └── index.html                      # Semantic HTML5 Web Studio translation interface
│
├── Alphabets.png                       # ASL fingerspelling reference chart (Letters A - Z)
├── signs.png                           # Conversational signs & dual-handed gestures reference chart
├── data.pickle                         # Serialized feature vectors (30,500 augmented vectors across 4 datasets)
├── model.p                             # Serialized Multi-Model classifier bundle (CNN weights + Random Forest)
├── hand_landmarker.task                # Google MediaPipe Hand Landmarker pre-trained model bundle
├── requirements.txt                    # Python project dependency manifest
├── .gitignore                          # Standard git exclusion rules
└── README.md                           # Comprehensive technical documentation
```

---

## 👥 Multi-Person Dataset Architecture

Variations in human hand morphology (finger lengths, palm aspect ratios, skin tones, joint flexibility) often degrade single-user models. Sign2Text adopts a **Multi-Person Dataset Architecture** comprising four independent datasets:

- **`data/Data 1/`**: Contributor 1 (42 classes $\times$ 100 images = 4,200 images).
- **`data/Data 2/`**: Contributor 2 (42 classes $\times$ 100 images = 4,200 images).
- **`data/Data 3/`**: Contributor 3 (42 classes $\times$ 100 images = 4,200 images).
- **`data/Data 4/`**: Contributor 4 (42 classes $\times$ 100 images = 4,200 images).
- **Total Raw Image Corpus**: **16,800 images** across all 4 datasets.

The discovery engine in `create_dataset.py` dynamically scans `./data/` for all numbered subdirectories (`0` to `41`), pooling samples across all contributors and logging per-dataset valid frame counts.

---

## 🏷️ Supported Sign Taxonomy (42 Classes)

The system supports **42 continuous classes** indexed from `0` to `41`:

```
[ 0] A          [ 1] B          [ 2] C          [ 3] D          [ 4] E
[ 5] F          [ 6] G          [ 7] H          [ 8] I          [ 9] J
[10] K          [11] L          [12] M          [13] N          [14] O
[15] P          [16] Q          [17] R          [18] S          [19] T
[20] U          [21] V          [22] W          [23] X          [24] Y
[25] Z          [26] Hello      [27] Done       [28] Thank You  [29] I Love you
[30] Sorry      [31] Please     [32] You are welcome.           [33] Help
[34] Stop       [35] Pain       [36] More       [37] How        [38] Fun
[39] Heart      [40] Play       [41] Love
```

### Taxonomy Classification
1. **Single-Hand Fingerspelling (Classes 0–25)**: Complete alphabet `A` through `Z`.
2. **Single-Hand Conversational Signs (Classes 26–32, 38, 41)**:
   - `Hello` (26), `Done` (27), `Thank You` (28), `I Love you` (29), `Sorry` (30), `Please` (31), `You are welcome.` (32), `Fun` (38), `Love` (41, finger heart gesture).
3. **Dual-Hand Conversational Signs (Classes 33–37, 39–40)**:
   - `Help` (33): Stacked vertical fist over flat palm base.
   - `Stop` (34): Stacked vertical chopping palm contacting flat palm base.
   - `Pain` (35): Two pointing index fingers facing inward with pulsating motion.
   - `More` (36): Both hands in flattened O-shapes touching fingertips.
   - `How` (37): Both curved hands rolling upward in unison.
   - `Heart` (39): Two curved hands meeting horizontally at index and thumb tips.
   - `Play` (40): Dual Y-hand shapes oscillating synchronously.

---

## 📐 Mathematical Formulations & Feature Engineering

### 1. 21-Joint Hand Landmark Topology
For each detected hand, MediaPipe extracts 21 anatomical landmarks:

$$\mathcal{L} = \{ \mathbf{l}_0, \mathbf{l}_1, \dots, \mathbf{l}_{20} \}, \quad \mathbf{l}_i = (x_i, y_i, z_i) \in [0.0, 1.0]^3$$

```plaintext
      (8) Index Tip        (12) Middle Tip      (16) Ring Tip       (20) Pinky Tip
         |                    |                    |                   |
      (7) DIP              (11) DIP             (15) DIP            (19) DIP
         |                    |                    |                   |
      (6) PIP              (10) PIP             (14) PIP            (18) PIP
         |                    |                    |                   |
      (5) MCP              (9) MCP              (13) MCP            (17) MCP
         \                    |                    /                   /
  (4) Thumb Tip               |                   /                   /
     \                        |                  /                   /
   (3) IP                     |                 /                   /
     \                        |                /                   /
   (2) MCP                    |               /                   /
     \                        |              /                   /
   (1) CMC                    |             /                   /
        \                     |            /                   /
         ------------------- (0) Wrist ------------------------
```

### 2. Single-Hand Coordinate Normalization (42 Floats)
To achieve complete translation invariance, coordinates are shifted relative to their bounding box minimum:

$$x_{\min} = \min_{i} x_i, \quad y_{\min} = \min_{i} y_i$$

$$x'_i = x_i - x_{\min}, \quad y'_i = y_i - y_{\min} \quad \forall \; i \in \{0, \dots, 20\}$$

The single-hand feature vector is padded with 42 zeros to preserve a constant 84-dimensional feature width:

$$\mathbf{v}_{\text{1-hand}} = [x'_0, y'_0, x'_1, y'_1, \dots, x'_{20}, y'_{20}, \underbrace{0.0, 0.0, \dots, 0.0}_{42 \text{ zeros}}] \in \mathbb{R}^{84}$$

### 3. Dual-Hand Spatial Slot Assignment (84 Floats)
When two hands are present, they are assigned to spatial slots deterministically to maintain coordinate consistency regardless of detection ordering:
- **Vertically Stacked Signs (`Help`, `Stop`)**:
  - The hand with lower mean $y$ (higher in the frame) is assigned to **Slot 1**.
  - The base hand is assigned to **Slot 2**.
- **Horizontally Separated Signs (`Pain`, `More`, `How`, `Heart`, `Play`)**:
  - The hand with lower mean $x$ (left side) is assigned to **Slot 1**.
  - The right-side hand is assigned to **Slot 2**.

Both hands are normalized against the **unified two-hand minimum bounding envelope**:

$$X_{\min} = \min(x_{\min}^{(1)}, x_{\min}^{(2)}), \quad Y_{\min} = \min(y_{\min}^{(1)}, y_{\min}^{(2)})$$

$$\mathbf{v}_{\text{2-hand}} = [x_{i}^{(1)} - X_{\min}, \; y_{i}^{(1)} - Y_{\min}, \;\dots, \; x_{i}^{(2)} - X_{\min}, \; y_{i}^{(2)} - Y_{\min}] \in \mathbb{R}^{84}$$

### 4. Margin-Aware Unknown Sign Detection
With 42 discrete classes, random uniform probability is:

$$P_{\text{uniform}} = \frac{1}{42} \approx 0.0238 \quad (2.38\%)$$

A rigid threshold (e.g., flat $0.50$) falsely rejects legitimate signs during camera motion or lighting changes. Sign2Text employs a **margin-aware confidence gate**:

$$\Delta P = P_{(1)} - P_{(2)}$$

$$\text{IsKnown} = \begin{cases} 
\text{True} & \text{if } P_{(1)} \ge 0.38 \\
\text{True} & \text{if } P_{(1)} \ge 0.28 \;\land\; \Delta P \ge 0.08 \\
\text{False} & \text{otherwise} \implies \text{"Unknown Sign"}
\end{cases}$$

If $P_{(1)}$ is dominant ($P_{(1)} \ge 0.28$) with clear separation over the runner-up ($\Delta P \ge 0.08$), the prediction is accepted. Genuinely random or unformed hand shapes are classified as `"Unknown Sign"`.

### 5. Anatomical Disambiguation Guards
- **ASL Fist Guard (`T`, `A`, `S`, `N`, `M`, `E`)**:
  For curled-fist letters, finger extension metrics are computed relative to palm span $D_{\text{palm}} = \|\mathbf{l}_9 - \mathbf{l}_0\|_2$:
  $$E_{\text{idx}} = \frac{\|\mathbf{l}_8 - \mathbf{l}_5\|_2}{D_{\text{palm}}}, \quad E_{\text{mid}} = \frac{\|\mathbf{l}_{12} - \mathbf{l}_9\|_2}{D_{\text{palm}}}$$
  When $E_{\text{idx}} < 0.52$ and $E_{\text{mid}} < 0.52$, the posture is validated as an authentic fist sign, preventing flickering to unknown.
- **Heart (39) vs C (2)**:
  Enforces that single-hand inputs are restricted to `C`, while dual-hand inputs with fingertips close ($d_{\text{idx}} < 0.18, d_{\text{thumb}} < 0.18$) resolve to `Heart`.
- **Help (33) vs Stop (34)**:
  Examines top-hand finger extension. An open palm ($E_{\text{mid}} \ge 0.62$) resolves to `Stop`; a closed fist ($E_{\text{mid}} < 0.62$) resolves to `Help`.

---

## 🔬 Multi-Model AI Architecture (CNN + Random Forest)

```
                            ┌────────────────────────────────────────────────────────┐
                            │               Input Vector (84 Floats)                 │
                            └───────────────────────────┬────────────────────────────┘
                                                        │
                         ┌──────────────────────────────┴──────────────────────────────┐
                         ▼                                                             ▼
         ┌──────────────────────────────┐                              ┌──────────────────────────────┐
         │     Stage 1: Deep 1D-CNN     │                              │       Raw Coordinates        │
         │      Pattern Recognizer      │                              │      (Scale Normalized)      │
         └──────────────┬───────────────┘                              └──────────────┬───────────────┘
                        │                                                             │
                        ▼ (64-D Latent Embeddings)                                    ▼ (84-D Geometries)
         ┌────────────────────────────────────────────────────────────────────────────┐
         │             Fused Multi-Model Representation (148 Dimensions)              │
         └──────────────────────────────────────┬─────────────────────────────────────┘
                                                │
                                                ▼
         ┌────────────────────────────────────────────────────────────────────────────┐
         │               Stage 2: Random Forest Ensemble (100 Trees)                  │
         └──────────────────────────────────────┬─────────────────────────────────────┘
                                                │
                                                ▼
                               ┌─────────────────────────────────┐
                               │   Calibrated Class Prediction   │
                               │   & Confidence Distribution     │
                               └─────────────────────────────────┘
```

### Stage 1: Deep 1D-CNN Pattern Recognizer
Defined in `model_architecture.py` as `CNNPatternRecognizer`:
- **Input Reshaping**: Converts the 84-D vector into a 2-channel 42-length tensor:
  $$\mathbf{X}_{\text{tensor}} \in \mathbb{R}^{B \times 2 \times 42}$$
- **Conv Block 1**: Two 1D convolutions ($2 \to 64$ channels, kernel size 3, padding 1), Batch Normalization, LeakyReLU ($\alpha = 0.1$), and MaxPool1d ($42 \to 21$). Captures inter-joint kinematic vectors.
- **Conv Block 2**: Two 1D convolutions ($64 \to 128$ channels), Batch Normalization, LeakyReLU, and AdaptiveAvgPool1d ($128 \times 1$).
- **Latent Embedding**: Dense layer with Batch Normalization and Dropout ($p = 0.25$) outputting a **64-dimensional feature vector**.

### Stage 2: Random Forest Ensemble Decision Classifier
Defined in `model_architecture.py` as `MultiModelSignRecognizer`:
- Horizontally stacks the CNN embeddings (64-D) with the scale-normalized landmark coordinates (84-D) into a **148-dimensional fused feature space**.
- Evaluates 100 decision trees (`max_depth=25`, `random_state=42`) using parallel CPU execution (`n_jobs=-1`).
- Generates probability distribution $P(c \mid \mathbf{v}_{\text{fused}})$ across all 42 classes.

---

## 📊 Experimental Results & Evaluation

### Training & Validation Convergence
The model was trained on the combined 4-dataset corpus:
- **Raw Samples**: 30,500 landmark vectors.
- **Partitioning**: 80% Train (24,400 raw samples) / 20% Held-Out Test (6,100 strictly unseen samples).
- **Augmentation on Train Split**: 4x invariant coverage (landmark sensor jitter $\sigma = 0.010$, natural center-of-mass rotations $\pm 10^\circ$), yielding **97,600 augmented training samples**.

```plaintext
[Stage 1] Training CNN Pattern Recognizer on cpu (Epochs: 3, Batch Size: 256)...
  Epoch [01/03] - Loss: 0.3482 | Train Acc: 92.87% | Val Acc: 99.70% (74.2s)
  Epoch [02/03] - Loss: 0.0256 | Train Acc: 99.46% | Val Acc: 99.66% (74.1s)
  Epoch [03/03] - Loss: 0.0189 | Train Acc: 99.56% | Val Acc: 99.25% (71.9s)
[Stage 1 Complete] Best CNN Pattern Validation Accuracy: 99.70%

[Multi-Model Feature Fusion] Extracting deep CNN pattern embeddings...
  Fused Feature Representation: 148 dimensions (64 Deep CNN Patterns + 84 Landmark Coordinates) [10.2s]

[Stage 2] Training Random Forest on 97600 fused samples across 42 classes...
[Stage 2 Complete] Random Forest training finished in 66.6s!
```

### Held-Out Test Set Performance (6,100 Samples)
- **Overall Multi-Model Test Accuracy**: **99.95%**
- **Macro Average F1-Score**: **1.00**
- **Weighted Average F1-Score**: **1.00**

### Per-Class Metrics Table

| Class ID | Sign Label | Hand Type | Precision | Recall | F1-Score | Test Support |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | `A` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **1** | `B` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **2** | `C` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **3** | `D` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **4** | `E` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **5** | `F` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **6** | `G` | 1-Hand | 1.00 | 1.00 | 1.00 | 152 |
| **7** | `H` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **8** | `I` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **9** | `J` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **10** | `K` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **11** | `L` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **12** | `M` | 1-Hand | 1.00 | 0.99 | 1.00 | 160 |
| **13** | `N` | 1-Hand | 0.99 | 1.00 | 1.00 | 160 |
| **14** | `O` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **15** | `P` | 1-Hand | 1.00 | 1.00 | 1.00 | 159 |
| **16** | `Q` | 1-Hand | 1.00 | 1.00 | 1.00 | 154 |
| **17** | `R` | 1-Hand | 1.00 | 1.00 | 1.00 | 159 |
| **18** | `S` | 1-Hand | 0.99 | 1.00 | 1.00 | 160 |
| **19** | `T` | 1-Hand | 0.99 | 1.00 | 1.00 | 160 |
| **20** | `U` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **21** | `V` | 1-Hand | 1.00 | 0.99 | 1.00 | 160 |
| **22** | `W` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **23** | `X` | 1-Hand | 1.00 | 0.99 | 1.00 | 159 |
| **24** | `Y` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **25** | `Z` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **26** | `Hello` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **27** | `Done` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **28** | `Thank You` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **29** | `I Love you` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **30** | `Sorry` | 1-Hand | 1.00 | 1.00 | 1.00 | 157 |
| **31** | `Please` | 1-Hand | 1.00 | 1.00 | 1.00 | 158 |
| **32** | `You are welcome.` | 1-Hand | 1.00 | 1.00 | 1.00 | 159 |
| **33** | `Help` | 2-Hand | 1.00 | 1.00 | 1.00 | 77 |
| **34** | `Stop` | 2-Hand | 1.00 | 1.00 | 1.00 | 52 |
| **35** | `Pain` | 2-Hand | 1.00 | 1.00 | 1.00 | 75 |
| **36** | `More` | 2-Hand | 1.00 | 1.00 | 1.00 | 79 |
| **37** | `How` | 2-Hand | 1.00 | 1.00 | 1.00 | 80 |
| **38** | `Fun` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **39** | `Heart` | 2-Hand | 1.00 | 1.00 | 1.00 | 80 |
| **40** | `Play` | 2-Hand | 1.00 | 1.00 | 1.00 | 80 |
| **41** | `Love` | 1-Hand | 1.00 | 1.00 | 1.00 | 160 |
| **Overall** | **Accuracy** | — | — | — | **1.00** | **6,100** |

---

## 🛠️ Codebase File-by-File Technical Breakdown

### `app.py`
The primary web application server:
- **Framework**: Flask 3.0 + Flask-SocketIO.
- **Camera Infrastructure**: Includes `CameraGrabber`, a dedicated background daemon thread draining OpenCV DirectShow/MSMF buffers to prevent latency accumulation.
- **Dynamic Downscaling**: Scales input frames larger than 360 px width down to 360 px, achieving a **4x CPU inference speedup** with zero loss of MediaPipe coordinate precision.
- **Inference Pipeline**: Executes MediaPipe hand detection, spatial normalization, Multi-Model prediction, anatomical disambiguation guards, margin-aware unknown filtering, and temporal consensus smoothing.
- **Endpoints**: Exposes `/api/status`, `/api/prediction`, `/api/predict_frame`, `/video_feed`, `/api/camera/toggle`, and `/api/speak`.

### `model_architecture.py`
The architectural definition for the hybrid classifier:
- **`CNNPatternRecognizer(nn.Module)`**: PyTorch 1D-CNN feature pyramid. Converts $(2, 42)$ landmark coordinate sequences into a 64-dimensional deep topological embedding.
- **`MultiModelSignRecognizer`**: Scikit-learn compatible wrapper exposing `.predict()`, `.predict_proba()`, `.predict_sign()`, `.classes_`, and `.n_features_in_`. Combines CNN embeddings with coordinate geometries (148 dimensions) and executes margin-aware unknown sign detection.
- **Custom Serialization**: Implements custom `__getstate__` and `__setstate__` to bundle both PyTorch weights and scikit-learn models inside a single pickle file (`model.p`).

### `train_classifier.py`
The training and validation orchestrator:
- **Zero-Leakage Splitting**: Splits raw `data.pickle` samples into 80% Train and 20% Held-Out Test prior to generating synthetic variations.
- **Realistic Invariant Augmentation**: Injects Gaussian sensor jitter ($\sigma = 0.010$) and center-of-mass rotations ($\pm 10^\circ$), expanding the training split to 97,600 samples.
- **Stage 1 Execution**: Trains the CNN pattern recognizer using cross-entropy loss, Adam optimization, and plateau learning rate scheduling.
- **Stage 2 Execution**: Extracts deep embeddings, constructs 148-D fused vectors, and fits the 100-tree Random Forest classifier across all available CPU threads.
- **Metrics Generation**: Computes accuracy, precision, recall, and F1-score over the strictly held-out test split and writes the bundle to `model.p`.

### `create_dataset.py`
The automated multi-person landmark extraction engine:
- **Dataset Discovery**: `discover_datasets()` traverses `./data/` to identify all directories containing numbered class folders (`0` through `41`).
- **Feature Extraction**: Runs MediaPipe HandLandmarker to extract 21 joints per hand.
- **Normalization & Mirroring**: Normalizes single hands to local origins and dual hands to unified envelopes. Applies horizontal mirroring ($1.0 - x$) on single-hand classes to support both left and right hands.
- **Persistence**: Serializes the feature vectors and class labels to `data.pickle`.

### `collect_imgs.py`
The training image capture tool:
- **Dataset CLI Routing**: Supports `--dataset "Data X"` to record images directly into specified contributor folders.
- **Interactive Prompts**: Automatically identifies existing contributor folders and suggests the next index.
- **Visual Feedback**: Renders bounding boxes, landmark skeleton lines, countdown overlays, and capture progress bars in OpenCV.

### `inference_classifier.py`
The standalone desktop OpenCV GUI application:
- Operates independently of the web browser.
- Captures webcam video, runs local Multi-Model inference, and renders on-screen HUDs with bounding boxes, predicted sign labels, and top-3 confidence meters.
- Includes keybindings: `Q`/`ESC` to quit, `C` to clear accumulated text, `M` to toggle mirror view.

### `templates/index.html`
Semantic HTML5 user interface:
- Modern two-column workspace layout with glassmorphic cards.
- Viewfinder container with corner reticle brackets (`⌜ ⌝ ⌞ ⌟`) and animated live state indicators.
- Text studio with trio action buttons (Backspace, Space, Speak) and modal dialogs for settings and ASL sign guides.

### `static/css/style.css`
Modular CSS3 styling system:
- Centralized CSS Custom Properties for immediate Light/Dark theme switching.
- Custom keyframe animations (`pulseLive`, `reticleFocus`) and hold progress bar styling.
- Responsive flexbox/grid layout optimized across desktop, tablet, and mobile browsers.

### `static/js/main.js`
Client-side JavaScript application:
- **WebRTC Camera Stream**: Captures video frames from `navigator.mediaDevices.getUserMedia` and renders to an off-screen canvas.
- **WebSocket Communication**: Sends base64 frames to the backend and receives real-time prediction payloads via Socket.IO.
- **Canvas Skeleton Renderer**: Draws 21 joint circles and anatomical connecting bones at 60 FPS over the video canvas.
- **Steady-Hold Timer**: Tracks gesture stability over 1.0 second and triggers automatic character appending and audio commit chimes.
- **Speech Synthesis**: Integrates browser Web Speech API for natural word and sentence reading with selectable voices.

---

## 🎨 Web Studio User Interface Architecture

The Sign2Text web studio is designed around modern human-centered interface standards:

1. **Dual Theme Engine (Light & Dark)**:
   - **Light Mode**: Pure white cards (`#ffffff`), subtle borders (`#e2e8f0`), dark slate typography (`#0f172a`), and royal blue accents (`#2563eb`).
   - **Dark Mode**: Deep black backdrop (`#070a13`), midnight navy cards (`#0f172a`), deep blue camera wells (`#172554`), and bright cyan indicators.
   - Preserves user preference in browser `localStorage`.

2. **Camera Reticle Viewfinder**:
   - Displays corner reticle alignment brackets and an open-palm icon in the standby state.
   - Upon camera activation, renders live 60 FPS skeleton overlays directly aligned with user hand movements.

3. **Live Hold-to-Commit Progress Bar**:
   - Visualizes hold duration (0% to 100% over 1,000 ms).
   - Upon reaching 100%, the sign is committed to the text accumulation buffer with an audio chime confirmation.

4. **Natural Word Vocalization Engine**:
   - Fingerspelled letters assemble into active words without disruptive letter-by-letter speech.
   - When a pause (1.1s) or space is registered, the completed word is spoken naturally as a cohesive unit.

---

## 🚀 Installation & Getting Started

### 1. Prerequisites
- **Python**: 3.9 or higher (Python 3.10 / 3.11 recommended).
- **Webcam**: Standard USB or integrated webcam.

### 2. Setup Environment
```powershell
# Clone the repository
git clone https://github.com/your-username/sign2text.git
cd sign2text

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 3. Launch the Web Translation Studio
```powershell
python app.py
```
Open your browser to:
- **Local Browser**: `http://127.0.0.1:5000`
- **Local Network**: `http://<YOUR_LOCAL_IP>:5000`

### 4. Launch the Standalone Desktop HUD
```powershell
python inference_classifier.py
```

---

## 🧪 Dataset Collection & Retraining Workflow

To add new contributors or custom sign classes:

### Step 1: Capture Frames for a Contributor
```powershell
# Record frames into Data 5 for a new contributor
python collect_imgs.py --dataset "Data 5"

# Capture a specific sign class (e.g., Class 39 - Heart)
python collect_imgs.py --dataset "Data 5" --class_id 39
```

### Step 2: Extract Landmark Features
```powershell
python create_dataset.py
```
Scans all contributor folders, extracts 84-D normalized vectors, applies mirror augmentations, and saves to `data.pickle`.

### Step 3: Train Multi-Model Architecture
```powershell
python train_classifier.py
```
Trains the 1D-CNN pattern recognizer and Random Forest ensemble, evaluates held-out test accuracy, and exports the bundle to `model.p`.

---

## 🌐 REST API & WebSocket Reference

### RESTful Endpoints

#### `GET /api/status`
Returns system diagnostics, active classes, and model health:
```json
{
  "status": "online",
  "model_loaded": true,
  "detector_loaded": true,
  "classes_count": 42,
  "two_hand_classes": ["Help", "Stop", "Pain", "More", "How", "Heart", "Play"],
  "camera_enabled": true,
  "server_camera_active": true
}
```

#### `POST /api/predict_frame`
Processes a base64-encoded frame from client WebRTC:
```json
// Request
{ "image": "data:image/jpeg;base64,...", "mirror": true }

// Response
{
  "hand_detected": true,
  "hand_count": 1,
  "text": "A",
  "confidence": 0.998,
  "category": "letter",
  "top3": [
    { "label": "A", "confidence": 0.998 },
    { "label": "S", "confidence": 0.001 },
    { "label": "T", "confidence": 0.001 }
  ],
  "bbox": [140, 100, 360, 380]
}
```

#### `POST /api/camera/toggle`
Controls server-side camera capture:
```json
// Request
{ "enabled": true }

// Response
{ "enabled": true }
```

### WebSocket Events

| Direction | Event Name | Payload | Description |
| :--- | :--- | :--- | :--- |
| **Client $\to$ Server** | `frame` | `{ "image": "<base64_data>", "mirror": true }` | Sends video frame for real-time analysis |
| **Server $\to$ Client** | `prediction` | Complete prediction dictionary | Broadcasts instantaneous predictions & landmarks |

---

## 📄 License & Acknowledgments

- **Author**: Dev M John
- **License**: MIT License
- **Technologies**: Google MediaPipe, PyTorch, Scikit-Learn, OpenCV, Flask, Bootstrap 5.
