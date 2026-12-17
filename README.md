<div align="center">

<img src="static/logo/sign2text-logo-512.png" alt="Sign2Text Logo" width="128" height="128" />

<h1>Sign2Text</h1>

<hr />

<h3>Real-time American Sign Language (ASL) to text and speech translator for web and desktop.</h3>

<p>
  Recognizes 42 single-hand and two-hand ASL classes using MediaPipe 21-joint hand tracking, a PyTorch 1D-CNN pattern extractor, and a Random Forest ensemble. Includes a Flask + Socket.IO web studio (Light &amp; Dark themes, steady-hold sentence builder, Web Speech synthesis) and a standalone OpenCV desktop HUD.
</p>

<p>
  <a href="#ai-pipeline-1d-cnn--random-forest">
    <img src="https://img.shields.io/badge/TWO--STAGE_HYBRID_AI-MediaPipe_%2B_1D--CNN_%2B_Random_Forest-ffffff?style=for-the-badge&labelColor=0f172a" alt="Two-Stage Hybrid AI Pipeline" />
  </a>
</p>

<p>
  <a href="#web-translation-studio">
    <img src="https://img.shields.io/badge/WEB_STUDIO-FLASK_%2B_SOCKET.IO-2563eb?style=for-the-badge&logo=flask&logoColor=white&labelColor=334155" alt="Web Studio" />
  </a>
  <a href="#standalone-desktop-hud">
    <img src="https://img.shields.io/badge/DESKTOP_HUD-OPENCV_GUI-15803d?style=for-the-badge&logo=opencv&logoColor=white&labelColor=334155" alt="Desktop HUD" />
  </a>
  <a href="#installation--how-to-run">
    <img src="https://img.shields.io/badge/HOW_TO_RUN-QUICK_START-0284c7?style=for-the-badge&logo=python&logoColor=white&labelColor=334155" alt="Quick Start" />
  </a>
</p>

<p>
  <a href="#installation--how-to-run">Quick Start</a> ·
  <a href="#tech-stack">Tech Stack</a> ·
  <a href="#supported-asl-classes-42-classes">Supported Signs</a> ·
  <a href="#project-structure">Project Structure</a> ·
  <a href="#dataset--retraining-workflow">Retraining</a> ·
  <a href="#rest-api--websocket-reference">API Reference</a> ·
  <a href="Project%20Report.md">Project Report</a>
</p>

<p>
  <img src="https://img.shields.io/badge/classes-42%20ASL-2563eb?style=flat-square" alt="42 ASL Classes" />
  <img src="https://img.shields.io/badge/hands-1--Hand%20%26%202--Hand-0ea5e9?style=flat-square" alt="1-Hand and 2-Hand" />
  <img src="https://img.shields.io/badge/dataset-16%2C800%20images-7c3aed?style=flat-square" alt="16,800 Images" />
  <img src="https://img.shields.io/badge/vectors-30%2C500%20(84--D)-4f46e5?style=flat-square" alt="30,500 Vectors" />
  <img src="https://img.shields.io/badge/fusion-148--D%20(CNN%2BRF)-ea580c?style=flat-square" alt="148-D Feature Fusion" />
  <img src="https://img.shields.io/badge/inference-local-16a34a?style=flat-square" alt="Local Inference" />
  <img src="https://img.shields.io/badge/port-5000-0284c7?style=flat-square" alt="Port 5000" />
  <br />
  <img src="https://img.shields.io/badge/vision-MediaPipe%20HandLandmarker-f59e0b?style=flat-square" alt="MediaPipe HandLandmarker" />
  <img src="https://img.shields.io/badge/models-PyTorch%20%2B%20Scikit--Learn-334155?style=flat-square" alt="PyTorch and Scikit-Learn" />
  <img src="https://img.shields.io/badge/author-Dev%20M%20John-0f172a?style=flat-square" alt="Author Dev M John" />
</p>

</div>

---

<p align="center">
  <img src="data/demo.png" alt="Sign2Text Web Translation Studio Demo" width="820" />
</p>

## Overview & Key Features

**Sign2Text** is a local computer vision and machine learning application that translates American Sign Language (ASL) gestures into text and spoken audio in real time.

- **Single-Hand & Two-Hand Recognition**: Tracks up to 2 hands (`num_hands=2`) using Google MediaPipe `HandLandmarker` and classifies **42 classes** (`0`–`41`), covering fingerspelling (`A`–`Z`) and conversational phrases.
- **Two-Stage Hybrid AI**: Combines a PyTorch 1D-CNN (`CNNPatternRecognizer`, 64-D embeddings) with normalized 84-D spatial landmarks into a **148-D fused vector** classified by a 100-tree Random Forest (`MultiModelSignRecognizer`).
- **Dual Runtime Modes**:
  - **Web Translation Studio** (`app.py`): Flask + Flask-SocketIO server with live MJPEG server camera feed or WebRTC browser camera capture, Canvas skeleton overlay, Light/Dark themes, and ASL reference charts (`Alphabets.png`, `signs.png`).
  - **Standalone Desktop HUD** (`inference_classifier.py`): Direct OpenCV window with real-time landmark rendering, bounding boxes, and confidence labels.
- **Sentence Builder & Speech Output**:
  - **Steady-Hold Auto-Append**: Commits a recognized sign after holding it steady for `1000 ms` (`HOLD_COMMIT_THRESHOLD_MS`) with a dual-tone Web Audio chime.
  - **Word-Level Vocalization**: Buffers fingerspelled letters and speaks completed words after a `1100 ms` pause (`WORD_PAUSE_SPEAK_MS`) via the browser's `SpeechSynthesis` API (with selectable system voices and optional Windows host fallback via `System.Speech`).
- **Disambiguation & Unknown Filtering**: Includes anatomical finger-extension guards (`G`/`H`/`Sorry`/`T`, `Heart` vs `C`, `Help` vs `Stop`), a 4-frame temporal consensus filter, and margin-aware `Unknown Sign` rejection.

> **Detailed Project Report**: For full mathematical formulations, experimental evaluation & per-class metrics, and a file-by-file technical breakdown, see [Project Report.md](Project%20Report.md).

---

## Tech Stack

| Layer | Technology | Role in Sign2Text |
| :--- | :--- | :--- |
| **Hand Tracking** | MediaPipe Tasks Vision (`hand_landmarker.task`) | Detects up to 2 hands and extracts 21 3D landmarks per hand |
| **Deep Learning** | PyTorch (`CNNPatternRecognizer`) | 1D-CNN extracting 64-D latent embeddings from `(2, 42)` coordinate sequences |
| **Ensemble Classifier** | Scikit-Learn (`RandomForestClassifier`) | 100-tree ensemble (`max_depth=25`) on 148-D fused CNN + landmark features |
| **Image & Video** | OpenCV (`opencv-python`), NumPy | Webcam capture (`DSHOW`/`MSMF`/`ANY`), frame resizing, MJPEG encoding, desktop HUD |
| **Web Backend** | Flask, Flask-SocketIO, WTForms, ItsDangerous | REST endpoints, static asset serving, MJPEG streaming, Socket.IO real-time prediction |
| **Web Frontend** | HTML5, CSS3, ES6+ JavaScript, Bootstrap 5.3.2, FontAwesome 6.4.0, Socket.IO 4.7.2 | Responsive studio UI, Canvas landmark rendering, Light/Dark theme persistence |
| **Speech & Audio** | Web Speech API (`SpeechSynthesis`), Web Audio API (`AudioContext`) | Spoken word/sentence output, voice selection, and auto-commit confirmation chimes |

---

## Project Structure

```plaintext
sign2text - final/
├── app.py                      # Flask + SocketIO server, CameraGrabber, REST APIs, inference pipeline
├── inference_classifier.py     # Standalone OpenCV desktop HUD application
├── model_architecture.py       # CNNPatternRecognizer (PyTorch) & MultiModelSignRecognizer (CNN + RF)
├── create_dataset.py           # Multi-dataset discovery & 84-D landmark extraction -> data.pickle
├── train_classifier.py         # 80/20 split, augmentation, Stage 1 CNN + Stage 2 RF training -> model.p
├── collect_imgs.py             # Webcam dataset capture utility with landmark skeleton overlay
├── requirements.txt            # Python package dependencies
├── hand_landmarker.task        # MediaPipe HandLandmarker model bundle
├── model.p                     # Serialized MultiModelSignRecognizer bundle
├── data.pickle                 # Serialized dataset (30,500 vectors, 84 features, 42 classes)
├── Alphabets.png               # ASL A-Z fingerspelling chart (used in Sign Guide modal)
├── signs.png                   # ASL phrases & gestures chart (used in Sign Guide modal)
├── Project Report.md           # Detailed technical project report, math formulations & evaluation
├── templates/
│   └── index.html              # Web Studio HTML template
├── static/
│   ├── css/style.css           # Light/Dark themes, viewfinder reticle, layout styles
│   ├── js/main.js              # Camera controller, Canvas skeleton renderer, hold timer, TTS
│   └── logo/                   # Project square logos (SVG, PNG 64–1024px, WebP, ICO)
└── data/
    ├── Data 1/                 # Contributor 1 images (42 classes x 100 = 4,200 images)
    ├── Data 2/                 # Contributor 2 images (42 classes x 100 = 4,200 images)
    ├── Data 3/                 # Contributor 3 images (42 classes x 100 = 4,200 images)
    ├── Data 4/                 # Contributor 4 images (42 classes x 100 = 4,200 images)
    ├── audio/                  # Optional easter-egg audio clips (fahh.mp3, bku.mp3)
    └── demo.png                # Annotated Web Studio interface preview
```

---

## Installation & How to Run

### 1. Prerequisites
- **Python 3.9+**
- **Webcam** (USB or built-in camera for live sign recognition)

### 2. Install Dependencies

Create and activate a virtual environment, then install the packages listed in `requirements.txt`:

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Applications

#### Web Translation Studio
Start the Flask + Socket.IO server (`0.0.0.0:5000`):
```powershell
python app.py
```
Then open your browser to:
- **Local Machine**: `http://127.0.0.1:5000` (or `http://localhost:5000`)
- **Local Network**: `http://<YOUR_LOCAL_IP>:5000` (printed in the terminal on startup)

> Press `Ctrl+C` in the terminal to stop the server and release the camera.

#### Standalone Desktop HUD
Run the OpenCV desktop window directly (independent of the web server):
```powershell
python inference_classifier.py
```
- Press `Q` or `ESC` to close the window and release the camera.

*(Note: Both `model.p` and `hand_landmarker.task` are already present in the project directory. If `hand_landmarker.task` is missing, `create_dataset.py` and `inference_classifier.py` download it automatically from Google MediaPipe Storage.)*

---

## Supported ASL Classes (42 Classes)

The classifier recognizes **42 discrete classes** (`0` through `41`) defined in `LABELS_DICT`:

| Category | Class IDs | Labels |
| :--- | :--- | :--- |
| **Single-Hand Fingerspelling** | `0`–`25` | `A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`, `I`, `J`, `K`, `L`, `M`, `N`, `O`, `P`, `Q`, `R`, `S`, `T`, `U`, `V`, `W`, `X`, `Y`, `Z` |
| **Single-Hand Phrases & Signs** | `26`–`32`, `38`, `41` | `Hello` (`26`), `Done` (`27`), `Thank You` (`28`), `I Love you` (`29`), `Sorry` (`30`), `Please` (`31`), `You are welcome.` (`32`), Easter-egg gesture (`38`), `Love` (`41`) |
| **Two-Hand Signs** | `33`–`37`, `39`, `40` | `Help` (`33`), `Stop` (`34`), `Pain` (`35`), `More` (`36`), `How` (`37`), `Heart` (`39`), `Play` (`40`) |

### Reference Sign Charts

| ASL Alphabets (A–Z) | Conversational Signs & Gestures |
| :---: | :---: |
| <img src="Alphabets.png" alt="ASL Alphabets (A-Z) Reference Chart" width="420" /> | <img src="signs.png" alt="Conversational Signs and Gestures Guide" width="420" /> |

---

## AI Pipeline (1D-CNN + Random Forest)

1. **Hand Landmark Extraction (`MediaPipe HandLandmarker`)**:
   - Detects up to 2 hands (`num_hands=2`, detection/presence/tracking confidence `0.25` in `app.py` and `create_dataset.py`).
   - In `app.py`, frames wider than `640 px` are resized down to `640 px` width before detection.
2. **Unified 84-D Spatial Normalization**:
   - **1-Hand Signs**: Translates the 21 `(x, y)` landmarks relative to their local bounding-box minimum, scales by max extent, and pads the remaining 42 slots with zeros (`[42 floats, 42 zeros]`).
   - **2-Hand Signs**: Assigns hands deterministically to Slot 1 and Slot 2 (top-to-bottom when vertically stacked like `Help`/`Stop`; left-to-right when horizontally separated), normalizes against the combined two-hand origin, and scales by max extent (`84 floats`).
3. **Two-Stage Hybrid Classification (`model_architecture.py`)**:
   - **Stage 1 (`CNNPatternRecognizer`)**: Reshapes the 84-D vector into `(Batch, 2, 42)`, applies two 1D convolution blocks (`2 -> 32 -> 64` with `MaxPool1d(2)`, then `64 -> 128 -> 128` with `AdaptiveAvgPool1d(1)`), and outputs a **64-D latent embedding**.
   - **Stage 2 (`RandomForestClassifier`)**: Concatenates the 64-D CNN embedding with the 84-D normalized coordinates into a **148-D fused vector**, classified by 100 decision trees (`max_depth=25`).
4. **Post-Processing & Guards**:
   - Enforces hand-count compatibility (1-hand input cannot predict a 2-hand class and vice versa).
   - Applies anatomical finger-extension disambiguation (`G`/`H`/`Sorry`/`T`, `Heart` vs `C`, and `Help` vs `Stop`).
   - Rejects ambiguous inputs as `Unknown Sign` when confidence is below `0.28`, or below `0.38` with top-1 vs top-2 margin under `0.08` (with a fist-geometry allowance for curled-fist letters `T`, `A`, `S`, `N`, `M`, `E`).
   - Applies a 4-frame rolling consensus buffer (`collections.deque(maxlen=4)`).

---

## Dataset & Retraining Workflow

The workspace includes **16,800 raw images** across four contributor directories (`data/Data 1` through `data/Data 4`, 4,200 images each), which extract into **30,500** 84-D landmark vectors in `data.pickle` (with horizontal mirror augmentation applied to single-hand classes).

To collect new images and retrain `model.p`:

1. **Capture Images (`collect_imgs.py`)**:
   ```powershell
   # Capture into a contributor folder (e.g., Data 5)
   python collect_imgs.py --dataset "Data 5"

   # Capture a specific class ID (0-41)
   python collect_imgs.py --dataset "Data 5" --class_id 39
   ```
   *(Also supports `--new_only` to capture classes 33+.)*

2. **Extract Landmark Vectors (`create_dataset.py`)**:
   ```powershell
   python create_dataset.py
   ```
   Scans `./data/` for numbered class subdirectories and writes `data.pickle`.

3. **Train Hybrid Model (`train_classifier.py`)**:
   ```powershell
   python train_classifier.py
   ```
   Splits raw samples 80% train / 20% held-out test (`random_state=42`) before augmenting the training split with Gaussian sensor jitter (`sigma = 0.010`) and center-of-mass rotations, trains the 1D-CNN (3 epochs, batch size `256`, Adam `lr=0.003`) and 100-tree Random Forest, prints the classification report, and saves `model.p`.

---

## REST API & WebSocket Reference

### REST Endpoints (`app.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Web Translation Studio (`templates/index.html`) |
| `GET` | `/api/status` | Returns server status, `model_loaded`, `detector_loaded`, `classes_count`, `two_hand_classes`, camera state, and `latest` prediction |
| `GET` | `/api/prediction` | Returns the latest prediction JSON payload (`no-store` cache headers) |
| `POST` | `/api/predict_frame` | Accepts `{ "image": "<base64>", "mirror": true }` from WebRTC and returns prediction, confidence, `category`, `top3`, `hands`, and `bbox` |
| `POST` | `/api/camera/toggle` | Toggles or sets server-side camera capture (`{ "enabled": true/false }`) |
| `GET` | `/api/camera/status` | Returns `{ "enabled": ..., "server_camera_active": ... }` |
| `POST` | `/api/speak` | Accepts `{ "text": "...", "host": false }`; optionally invokes Windows `System.Speech` when `host: true` |
| `GET` | `/video_feed` | Multipart MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) from the server camera worker |
| `POST` | `/api/easter_egg/toggle` | Enables or disables optional easter-egg audio playback (`{ "enabled": true/false }`) |
| `GET`/`POST` | `/api/play_easter_egg`, `/api/play_love_easter_egg`, `/api/stop_easter_egg_audio` | Triggers or stops host audio playback for `data/audio/` clips when enabled |
| `GET` | `/local_image/<filename>`, `/data/audio/<filename>` | Serves local reference images (`Alphabets.png`, `signs.png`) and audio assets |

### WebSocket Events (Flask-SocketIO)
- **Client → Server (`frame`)**: Sends `{ "image": "<base64>", "mirror": true }` for real-time frame analysis.
- **Server → Client (`prediction`)**: Emits the latest prediction dictionary (`hand_detected`, `hand_count`, `text`, `confidence`, `category`, `top3`, `landmarks`, `hands`, `bbox`, `timestamp`).

---

<p align="center">
  Author: <a href="https://github.com/devmjohn"><strong>Devmjohn</strong></a>
</p>
