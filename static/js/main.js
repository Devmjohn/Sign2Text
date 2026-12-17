// ---------------- THEME MANAGEMENT (Light / Dark) ----------------
function initTheme() {
    const savedTheme = localStorage.getItem('s2t_theme') || 'light';
    setTheme(savedTheme);
}

function setTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('s2t_theme', theme);
}

function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    const nextTheme = current === 'dark' ? 'light' : 'dark';
    setTheme(nextTheme);
}

// Global App States
let cameraMode = 'server'; // 'server' default
let isCameraPowerOn = false; // Mockup starts with camera OFF showing reticle placeholder
let isMirrored = true;
let mediaStream = null;
let animationFrameId = null;
let socket = null;
let serverPollInterval = null;

// Auto-Append & Sentence Builder States
let autoAppendEnabled = true;
let autoSpeakWordsEnabled = true;
let activeFingerspelledWord = '';
let wordDebounceTimer = null;
let lastSpokenWord = '';
const WORD_PAUSE_SPEAK_MS = 1100;
let currentStableSign = '---';
let signHoldStartTime = 0;
const HOLD_COMMIT_THRESHOLD_MS = 1000;
let isCurrentlyCommitted = false;
let signDebounceTimer = 0;
const SIGN_GLITCH_TOLERANCE_MS = 180;
let lastCommittedSign = '';
let commitCooldownUntil = 0;
let recentHistory = [];
const _EGG_WORD = 'Fahhh';

// Easter Eggs Audio & Settings States
let easterEggsEnabled = localStorage.getItem('s2t_easter_eggs') !== 'false';
let currentPlayingEasterEggAudio = null;
let currentEasterEggSign = null;
let lastEggTriggerTime = 0;
let eggAudioObj = null;
let bkuAudioObj = null;

// Audio synthesizer
const synth = window.speechSynthesis;
let availableVoices = [];

// Landmark Bone Topology
const SKELETON_PAIRS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
];

// Guide catalog images
const guideCatalog = [
    { title: "ASL Complete Alphabet Reference Chart (A - Z)", src: "/local_image/Alphabets.png" },
    { title: "Conversational Signs & Gestures Guide Chart", src: "/local_image/signs.png" }
];

// DOM Elements
const webcamVideo = document.getElementById('webcamVideo');
const serverMjpegFeed = document.getElementById('serverMjpegFeed');
const overlayCanvas = document.getElementById('overlayCanvas');
const captureCanvas = document.getElementById('captureCanvas');
const overlayCtx = overlayCanvas.getContext('2d');
const captureCtx = captureCanvas.getContext('2d');
const cameraOffPlaceholder = document.getElementById('cameraOffPlaceholder');
const cameraLiveChip = document.getElementById('cameraLiveChip');

const liveSignText = document.getElementById('liveSignText');
const categoryBadge = document.getElementById('categoryBadge');
const handPresenceBadge = document.getElementById('handPresenceBadge');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceBar = document.getElementById('confidenceBar');
const holdMeterBar = document.getElementById('holdMeterBar');
const sentenceInput = document.getElementById('sentenceInput');
const charCountBadge = document.getElementById('charCountBadge');
const altCandidatesBox = document.getElementById('altCandidatesBox');

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initTheme();
    initVoices();
    initEasterEggSettings();
    initSocket();
    setupSentenceListeners();
    checkBackendStatus();

    // Set placeholder initial state
    updateCameraPowerUI();

    window.addEventListener('resize', syncCanvasDimensions);

    document.addEventListener('keydown', (e) => {
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
        if (e.code === 'Space' || e.code === 'Enter') {
            e.preventDefault();
            addCurrentSignToSentence();
        }
    });
});

// ---------------- CAMERA CONTROLS ----------------
function toggleCameraPower() {
    isCameraPowerOn = !isCameraPowerOn;
    updateCameraPowerUI();

    if (isCameraPowerOn) {
        if (cameraMode === 'browser') {
            startBrowserCamera();
        } else {
            switchCameraMode('server');
        }
    } else {
        stopBrowserCamera();
        webcamVideo.style.display = 'none';
        serverMjpegFeed.src = '';
        serverMjpegFeed.style.display = 'none';
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        resetDetectionDisplays();
        stopAllEasterEggSounds();
    }

    // Sync with backend toggle API
    fetch('/api/camera/toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: isCameraPowerOn })
    }).catch(() => {});
}

function updateCameraPowerUI() {
    const btn = document.getElementById('btnCamPower');
    const btnText = document.getElementById('btnCamPowerText');

    if (isCameraPowerOn) {
        btn.classList.add('is-active');
        btn.innerHTML = '<i class="fas fa-video-slash"></i> <span>Turn Off Camera</span>';
        cameraOffPlaceholder.style.display = 'none';
        cameraLiveChip.style.display = 'flex';
    } else {
        btn.classList.remove('is-active');
        btn.innerHTML = '<i class="fas fa-camera"></i> <span>Turn On Camera</span>';
        cameraOffPlaceholder.style.display = 'flex';
        cameraLiveChip.style.display = 'none';
    }
}

function switchCameraMode(mode) {
    cameraMode = mode;
    const engineSelect = document.getElementById('cameraEngineSelect');
    if (engineSelect) engineSelect.value = mode;

    if (!isCameraPowerOn) return;

    if (mode === 'browser') {
        serverMjpegFeed.src = '';
        serverMjpegFeed.style.display = 'none';
        startBrowserCamera();
    } else {
        stopBrowserCamera();
        webcamVideo.style.display = 'none';
        serverMjpegFeed.style.display = 'block';
        serverMjpegFeed.src = `/video_feed?t=${Date.now()}`;
        startServerPredictionPolling();
    }
}

async function startBrowserCamera() {
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: 'user'
            },
            audio: false
        });

        webcamVideo.srcObject = mediaStream;
        webcamVideo.style.display = 'block';
        await webcamVideo.play();
        syncCanvasDimensions();
        startFrameAnalysisLoop();
    } catch (err) {
        console.warn("[Camera] WebRTC browser access error, falling back to server feed:", err);
        switchCameraMode('server');
    }
}

function stopBrowserCamera() {
    if (animationFrameId) {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    webcamVideo.srcObject = null;
}

function syncCanvasDimensions() {
    const rect = document.getElementById('cameraWrapper').getBoundingClientRect();
    overlayCanvas.width = rect.width;
    overlayCanvas.height = rect.height;
}

// ---------------- SOCKET.IO REAL-TIME CONNECTION ----------------
function initSocket() {
    try {
        socket = io({ reconnectionDelay: 1000, reconnectionAttempts: 10 });

        socket.on('connect', () => {
            console.log("[Socket.io] Connected to server pipeline");
        });

        socket.on('disconnect', () => {
            console.log("[Socket.io] Disconnected from server");
        });

        socket.on('prediction', (data) => {
            if (isCameraPowerOn) {
                processDetectionResult(data);
            }
        });
    } catch (err) {
        console.warn("[Socket.io] Init error:", err);
    }
}

// ---------------- SERVER PREDICTION POLLER ----------------
let isPollingServer = false;
let pollTimerId = null;

function startServerPredictionPolling() {
    if (pollTimerId) clearTimeout(pollTimerId);

    async function pollTick() {
        if (!isCameraPowerOn || cameraMode !== 'server') {
            isPollingServer = false;
            return;
        }

        if (socket && socket.connected) {
            pollTimerId = setTimeout(pollTick, 1500);
            return;
        }

        if (!isPollingServer) {
            isPollingServer = true;
            try {
                const res = await fetch('/api/prediction?t=' + Date.now());
                if (res.ok) {
                    const data = await res.json();
                    processDetectionResult(data);
                }
            } catch (err) {
            } finally {
                isPollingServer = false;
            }
        }

        pollTimerId = setTimeout(pollTick, 100);
    }

    pollTick();
}

// ---------------- REAL-TIME FRAME INFERENCE LOOP ----------------
let isAnalyzing = false;
let lastFrameTime = performance.now();

function startFrameAnalysisLoop() {
    if (animationFrameId) cancelAnimationFrame(animationFrameId);

    async function frameTick() {
        if (!isCameraPowerOn || cameraMode !== 'browser') return;

        const now = performance.now();
        if (!isAnalyzing && (now - lastFrameTime > 50) && webcamVideo.readyState >= 2) {
            isAnalyzing = true;
            lastFrameTime = now;

            try {
                captureCtx.drawImage(webcamVideo, 0, 0, captureCanvas.width, captureCanvas.height);
                const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.75);

                if (socket && socket.connected) {
                    socket.emit('frame', { image: dataUrl, mirror: isMirrored });
                    isAnalyzing = false;
                } else {
                    const response = await fetch('/api/predict_frame', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ image: dataUrl, mirror: isMirrored })
                    });

                    if (response.ok) {
                        const result = await response.json();
                        processDetectionResult(result);
                    }
                    isAnalyzing = false;
                }
            } catch (e) {
                isAnalyzing = false;
            }
        }

        animationFrameId = requestAnimationFrame(frameTick);
    }

    animationFrameId = requestAnimationFrame(frameTick);
}

// ---------------- DETECTION RESULT PROCESSOR ----------------
function processDetectionResult(data) {
    if (!data) return;

    const isDetected = data.hand_detected;
    const signText = data.text || '---';
    const conf = data.confidence || 0.0;
    const category = data.category || 'letter';
    const landmarks = data.landmarks || [];
    const bbox = data.bbox || [];
    const top3 = data.top3 || [];

    // 1. Live Sign Text
    if (signText !== '---') {
        if (liveSignText.innerText !== signText) {
            liveSignText.innerText = signText;
            liveSignText.style.fontSize = signText.length > 7 ? '2.4rem' : '';
        }
    } else if (!isDetected) {
        if (liveSignText.innerText !== '---') {
            liveSignText.innerText = '---';
            liveSignText.style.fontSize = '';
        }
    }

    // Category badge
    let expectedCategory = 'A-Z Letter';
    if (category === 'unknown' || signText === 'Unknown Sign') {
        expectedCategory = '❓ Unknown Sign';
    } else if (easterEggsEnabled && ((data.easter_egg || signText === _EGG_WORD) || (data.love_easter_egg || signText === 'Love'))) {
        expectedCategory = '✨ Fun (Easter Egg)';
    } else if (category === 'phrase' || category === '2-hand') {
        expectedCategory = 'Phrase Gesture';
    }

    if (categoryBadge.innerText !== expectedCategory) {
        categoryBadge.innerText = expectedCategory;
    }

    // Rule: When the next sign is detected, stop the easter egg sound immediately
    if (currentPlayingEasterEggAudio !== null) {
        if (isDetected && signText !== '---' && signText !== currentEasterEggSign && conf >= 0.35) {
            stopAllEasterEggSounds();
        }
    }

    // Easter egg sound triggers (Rule: Play only one sound at a time)
    if (easterEggsEnabled) {
        if ((data.easter_egg || signText === _EGG_WORD) && conf >= 0.40) {
            playEasterEggSound();
        } else if ((data.love_easter_egg || signText === 'Love') && conf >= 0.40) {
            playLoveEasterEggSound();
        }
    }

    // 2. Confidence Score Badge
    const confPct = Math.round(conf * 100);
    const confStr = `${confPct}%`;
    if (confidenceValue.innerText !== confStr) {
        confidenceValue.innerText = confStr;
    }

    // 3. Draw Skeleton on Overlay Canvas (in Browser Mode)
    if (cameraMode === 'browser') {
        drawHandSkeleton(landmarks, bbox, signText, confPct);
    } else {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    // 4. Handle Auto-Append Hold Detector
    handleAutoAppend(isDetected, signText, conf);
}

// ---------------- DRAW SKELETON ON OVERLAY CANVAS ----------------
function drawHandSkeleton(landmarks, bbox, label, confidence) {
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    if (!landmarks || landmarks.length === 0) return;

    const canvasW = overlayCanvas.width;
    const canvasH = overlayCanvas.height;

    overlayCtx.save();
    if (isMirrored) {
        overlayCtx.translate(canvasW, 0);
        overlayCtx.scale(-1, 1);
    }

    const handLists = Array.isArray(landmarks[0]) ? landmarks : [landmarks];

    handLists.forEach((pts) => {
        // Draw bone links
        overlayCtx.lineWidth = 3;
        overlayCtx.lineCap = 'round';
        overlayCtx.strokeStyle = 'rgba(37, 99, 235, 0.85)';

        SKELETON_PAIRS.forEach(([i, j]) => {
            const p1 = pts[i];
            const p2 = pts[j];
            if (p1 && p2) {
                overlayCtx.beginPath();
                overlayCtx.moveTo(p1.x * canvasW, p1.y * canvasH);
                overlayCtx.lineTo(p2.x * canvasW, p2.y * canvasH);
                overlayCtx.stroke();
            }
        });

        // Draw joints
        pts.forEach((pt, idx) => {
            const x = pt.x * canvasW;
            const y = pt.y * canvasH;
            overlayCtx.beginPath();
            overlayCtx.arc(x, y, (idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20) ? 6 : 4, 0, 2 * Math.PI);
            overlayCtx.fillStyle = '#60a5fa';
            overlayCtx.fill();
            overlayCtx.strokeStyle = '#ffffff';
            overlayCtx.lineWidth = 1.5;
            overlayCtx.stroke();
        });
    });

    overlayCtx.restore();
}

// ---------------- AUTO-APPEND & STEADY HOLD DETECTION ----------------
function handleAutoAppend(isDetected, signText, confidence) {
    if (!autoAppendEnabled) {
        holdMeterBar.style.width = '0%';
        return;
    }

    const now = performance.now();

    if (!isDetected || signText === '---' || signText === 'Unknown Sign' || confidence < 0.60) {
        if (now - signDebounceTimer > SIGN_GLITCH_TOLERANCE_MS) {
            currentStableSign = '---';
            signHoldStartTime = 0;
            isCurrentlyCommitted = false;
            holdMeterBar.style.width = '0%';
            holdMeterBar.classList.remove('committed');
        }
        return;
    }

    signDebounceTimer = now;

    if (signText !== currentStableSign) {
        currentStableSign = signText;
        signHoldStartTime = now;
        isCurrentlyCommitted = false;
        holdMeterBar.style.width = '0%';
        holdMeterBar.classList.remove('committed');
        return;
    }

    if (isCurrentlyCommitted) return;

    const elapsedHold = now - signHoldStartTime;
    const progressPct = Math.min(100, Math.round((elapsedHold / HOLD_COMMIT_THRESHOLD_MS) * 100));
    holdMeterBar.style.width = `${progressPct}%`;

    if (elapsedHold >= HOLD_COMMIT_THRESHOLD_MS && !isCurrentlyCommitted) {
        if (signText !== lastCommittedSign || now > commitCooldownUntil) {
            commitSignToSentence(signText);
            isCurrentlyCommitted = true;
            lastCommittedSign = signText;
            commitCooldownUntil = now + 1500;
            holdMeterBar.classList.add('committed');
            playChimeSound();
        }
    }
}

function commitSignToSentence(sign) {
    if (!sign || sign === '---' || sign === 'Unknown Sign') return;

    const isPhrase = sign.length > 1;

    if (isPhrase) {
        if (activeFingerspelledWord.length > 0) {
            finishAndSpeakCurrentWord();
        }
        sentenceInput.value += (sentenceInput.value.length > 0 && !sentenceInput.value.endsWith(' ') ? ' ' : '') + sign + ' ';
        speakNativeWord(sign);
    } else {
        sentenceInput.value += sign;
        activeFingerspelledWord += sign;
        scheduleFingerspelledWordSpeech();
    }

    updateCharWordCounts();
    sentenceInput.scrollTop = sentenceInput.scrollHeight;
}

function addCurrentSignToSentence() {
    const current = liveSignText.innerText.trim();
    if (current && current !== '---' && current !== 'Unknown Sign') {
        commitSignToSentence(current);
    }
}

function scheduleFingerspelledWordSpeech() {
    if (!autoSpeakWordsEnabled) return;
    if (wordDebounceTimer) clearTimeout(wordDebounceTimer);

    wordDebounceTimer = setTimeout(() => {
        finishAndSpeakCurrentWord();
    }, WORD_PAUSE_SPEAK_MS);
}

function finishAndSpeakCurrentWord() {
    if (wordDebounceTimer) {
        clearTimeout(wordDebounceTimer);
        wordDebounceTimer = null;
    }

    const wordToSpeak = activeFingerspelledWord.trim();
    if (wordToSpeak.length > 0 && autoSpeakWordsEnabled && wordToSpeak !== lastSpokenWord) {
        lastSpokenWord = wordToSpeak;
        speakNativeWord(wordToSpeak);
    }
    activeFingerspelledWord = '';
}

function resetDetectionDisplays() {
    liveSignText.innerText = 'Hello';
    liveSignText.style.fontSize = '';
    confidenceValue.innerText = '0%';
    holdMeterBar.style.width = '0%';
    holdMeterBar.classList.remove('committed');
    stopAllEasterEggSounds();
}

// ---------------- SENTENCE LISTENERS & CONTROLS ----------------
function setupSentenceListeners() {
    document.getElementById('autoAppendSwitch').addEventListener('change', (e) => {
        autoAppendEnabled = e.target.checked;
        if (!autoAppendEnabled) holdMeterBar.style.width = '0%';
    });

    const autoSpeakSwitch = document.getElementById('autoSpeakSwitch');
    if (autoSpeakSwitch) {
        autoSpeakSwitch.addEventListener('change', (e) => {
            autoSpeakWordsEnabled = e.target.checked;
            if (!autoSpeakWordsEnabled && wordDebounceTimer) {
                clearTimeout(wordDebounceTimer);
                wordDebounceTimer = null;
            }
        });
    }

    sentenceInput.addEventListener('input', updateCharWordCounts);

    sentenceInput.addEventListener('keydown', (e) => {
        if (e.key === ' ' || e.key === 'Enter') {
            finishAndSpeakCurrentWord();
        }
    });
}

function updateCharWordCounts() {
    const text = sentenceInput.value.trim();
    const chars = sentenceInput.value.length;
    const words = text ? text.split(/\s+/).length : 0;
    charCountBadge.innerText = chars > 0 ? `${chars} chars • ${words} words` : '';
}

function addSpace() {
    finishAndSpeakCurrentWord();
    sentenceInput.value += ' ';
    updateCharWordCounts();
    sentenceInput.focus();
}

function backspace() {
    if (wordDebounceTimer) {
        clearTimeout(wordDebounceTimer);
        wordDebounceTimer = null;
    }
    if (activeFingerspelledWord.length > 0) {
        activeFingerspelledWord = activeFingerspelledWord.slice(0, -1);
    }
    sentenceInput.value = sentenceInput.value.slice(0, -1);
    updateCharWordCounts();
    sentenceInput.focus();
}

function clearSentence() {
    if (wordDebounceTimer) {
        clearTimeout(wordDebounceTimer);
        wordDebounceTimer = null;
    }
    activeFingerspelledWord = '';
    lastSpokenWord = '';
    if (synth) synth.cancel();
    stopAllEasterEggSounds();
    sentenceInput.value = '';
    updateCharWordCounts();
    sentenceInput.focus();
}

function copySentence() {
    const text = sentenceInput.value;
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
        const toast = document.getElementById('copiedToast');
        toast.classList.add('show');
        setTimeout(() => toast.classList.remove('show'), 2000);
    });
}

// ---------------- TEXT TO SPEECH ----------------
function initVoices() {
    if (!synth) return;
    const populate = () => {
        availableVoices = synth.getVoices().filter(v => v.lang.includes('en'));
        if (availableVoices.length === 0) {
            availableVoices = synth.getVoices();
        }
        const select = document.getElementById('settingsVoiceSelect');
        if (!select) return;
        select.innerHTML = '<option value="">Default Voice</option>';
        availableVoices.forEach((voice, i) => {
            const opt = document.createElement('option');
            opt.value = i;
            opt.textContent = `${voice.name} (${voice.lang})`;
            select.appendChild(opt);
        });
    };

    populate();
    if (speechSynthesis.onvoiceschanged !== undefined) {
        speechSynthesis.onvoiceschanged = populate;
    }
}

function getSelectedVoice() {
    const select = document.getElementById('settingsVoiceSelect');
    if (select && select.value !== "" && availableVoices[select.value]) {
        return availableVoices[select.value];
    }
    return null;
}

function testVoiceSpeech() {
    speakNativeWord("Hello, this is your speech synthesis voice test.");
}

function speakNativeWord(wordText) {
    if (!wordText || wordText === '---' || wordText === 'Unknown Sign' || !synth) return;
    if (wordText === _EGG_WORD) return;

    try {
        if (synth.paused) {
            synth.resume();
        }
        synth.cancel();

        const utterance = new SpeechSynthesisUtterance(wordText);
        const activeVoice = getSelectedVoice();
        if (activeVoice) {
            utterance.voice = activeVoice;
        }
        utterance.rate = 1.0;
        utterance.pitch = 1.0;

        synth.speak(utterance);
    } catch (err) {
        console.warn("[TTS] Error speaking word:", err);
    }
}

function speakSentence() {
    const text = sentenceInput.value.trim();
    if (!text || !synth) return;

    synth.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    const activeVoice = getSelectedVoice();
    if (activeVoice) {
        utterance.voice = activeVoice;
    }
    utterance.rate = 0.95;
    utterance.pitch = 1.0;
    synth.speak(utterance);
}

// ---------------- EASTER EGG AUDIO & RULES MANAGEMENT ----------------
function initEasterEggSettings() {
    const toggle = document.getElementById('easterEggSwitch');
    if (toggle) {
        toggle.checked = easterEggsEnabled;
        toggle.addEventListener('change', (e) => {
            setEasterEggsEnabled(e.target.checked);
        });
    }
    updateEasterEggUI();

    // Initial sync with backend
    fetch('/api/easter_egg/toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: easterEggsEnabled })
    }).catch(() => {});
}

function setEasterEggsEnabled(enabled) {
    easterEggsEnabled = Boolean(enabled);
    localStorage.setItem('s2t_easter_eggs', easterEggsEnabled ? 'true' : 'false');
    const toggle = document.getElementById('easterEggSwitch');
    if (toggle && toggle.checked !== easterEggsEnabled) {
        toggle.checked = easterEggsEnabled;
    }
    updateEasterEggUI();

    if (!easterEggsEnabled) {
        stopAllEasterEggSounds();
        if (categoryBadge && categoryBadge.innerText.includes('Easter Egg')) {
            categoryBadge.innerText = 'Phrase Gesture';
        }
    }

    // Sync with backend
    fetch('/api/easter_egg/toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: easterEggsEnabled })
    }).catch(() => {});
}

function updateEasterEggUI() {
    const badge = document.getElementById('easterEggBadge');
    if (badge) {
        if (easterEggsEnabled) {
            badge.className = 'badge bg-warning bg-opacity-10 text-warning border border-warning border-opacity-25';
            badge.innerText = '1 Sound at a Time • Auto-Stop';
        } else {
            badge.className = 'badge bg-secondary bg-opacity-10 text-muted border border-secondary border-opacity-25';
            badge.innerText = 'Disabled';
        }
    }
}

function getAudioObject(type) {
    if (type === 'fahh') {
        if (!eggAudioObj) {
            eggAudioObj = new Audio('/data/audio/fahh.mp3');
            eggAudioObj.preload = 'auto';
        }
        return eggAudioObj;
    } else if (type === 'bku') {
        if (!bkuAudioObj) {
            bkuAudioObj = new Audio('/data/audio/bku.mp3');
            bkuAudioObj.preload = 'auto';
        }
        return bkuAudioObj;
    }
    return null;
}

function stopAllEasterEggSounds() {
    if (eggAudioObj) {
        try {
            eggAudioObj.pause();
            eggAudioObj.currentTime = 0;
        } catch (e) {}
    }
    if (bkuAudioObj) {
        try {
            bkuAudioObj.pause();
            bkuAudioObj.currentTime = 0;
        } catch (e) {}
    }
    currentPlayingEasterEggAudio = null;
    currentEasterEggSign = null;

    // Send stop signal to server host audio as well
    fetch('/api/stop_easter_egg_audio', { method: 'POST' }).catch(() => {});
}

function triggerEasterEggSound(type, triggerSign) {
    if (!easterEggsEnabled) return;

    // Rule: If THIS exact sound is ALREADY actively playing, do not restart mid-stream
    if (currentEasterEggSign === triggerSign && currentPlayingEasterEggAudio && !currentPlayingEasterEggAudio.paused && !currentPlayingEasterEggAudio.ended) {
        return;
    }

    const now = Date.now();
    // Cooldown if same sign re-triggered immediately
    if (currentEasterEggSign === triggerSign && (now - lastEggTriggerTime < 1800)) {
        return;
    }

    // Rule 1: PLAY ONLY ONE SOUND AT A TIME
    // Stop any other currently playing easter egg sound immediately
    stopAllEasterEggSounds();

    const audio = getAudioObject(type);
    if (!audio) return;

    lastEggTriggerTime = now;
    currentEasterEggSign = triggerSign;
    currentPlayingEasterEggAudio = audio;

    try {
        audio.currentTime = 0;
        audio.onended = () => {
            if (currentPlayingEasterEggAudio === audio) {
                currentPlayingEasterEggAudio = null;
                currentEasterEggSign = null;
            }
        };

        const playPromise = audio.play();
        if (playPromise !== undefined) {
            playPromise.catch((err) => {
                console.warn(`[EasterEgg] Browser audio playback blocked for ${type}:`, err);
                if (easterEggsEnabled) {
                    const endpoint = type === 'fahh' ? '/api/play_easter_egg' : '/api/play_love_easter_egg';
                    fetch(endpoint, { method: 'POST' }).catch(() => {});
                }
            });
        }
    } catch (e) {
        console.warn("[EasterEgg] Playback exception:", e);
    }
}

function playEasterEggSound() {
    triggerEasterEggSound('fahh', _EGG_WORD);
}

function playLoveEasterEggSound() {
    triggerEasterEggSound('bku', 'Love');
}

window.addEventListener('pointerdown', () => {
    if (!eggAudioObj) {
        eggAudioObj = new Audio('/data/audio/fahh.mp3');
        eggAudioObj.load();
    }
    if (!bkuAudioObj) {
        bkuAudioObj = new Audio('/data/audio/bku.mp3');
        bkuAudioObj.load();
    }
}, { once: true });

function playChimeSound() {
    try {
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(587.33, audioCtx.currentTime);
        osc.frequency.exponentialRampToValueAtTime(880, audioCtx.currentTime + 0.15);
        gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.25);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.25);
    } catch (e) {}
}

// ---------------- SIGN REFERENCE GUIDE TABS ----------------
function switchGuideTab(index) {
    const item = guideCatalog[index];
    if (!item) return;

    document.getElementById('guideImg').src = item.src;
    document.getElementById('guideImgTitle').innerText = item.title;

    document.getElementById('tabChart1').classList.toggle('active', index === 0);
    document.getElementById('tabChart2').classList.toggle('active', index === 1);
}

// ---------------- MODAL CONTROLLERS ----------------
function openSignGuideModal() {
    const modalEl = document.getElementById('signGuideModal');
    if (!modalEl) return;
    if (typeof bootstrap !== 'undefined' && bootstrap.Modal) {
        const modal = bootstrap.Modal.getOrCreateInstance(modalEl);
        modal.show();
    } else {
        modalEl.classList.add('show');
        modalEl.style.display = 'block';
    }
}

function openSettingsModal() {
    const modalEl = document.getElementById('settingsModal');
    if (!modalEl) return;
    if (typeof bootstrap !== 'undefined' && bootstrap.Modal) {
        const modal = bootstrap.Modal.getOrCreateInstance(modalEl);
        modal.show();
    } else {
        modalEl.classList.add('show');
        modalEl.style.display = 'block';
    }
}

// ---------------- BACKEND HEALTH STATUS ----------------
async function checkBackendStatus() {
    try {
        const res = await fetch('/api/status');
        if (res.ok) {
            const data = await res.json();
            console.log("[Backend Status]", data);
        }
    } catch (e) {}
}
