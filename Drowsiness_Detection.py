from scipy.spatial import distance
from imutils import face_utils
from pygame import mixer
from collections import deque
from datetime import datetime
import numpy as np
import imutils
import dlib
import cv2
import time
import os
import threading
import webbrowser
from flask import Flask, render_template, Response
from flask_socketio import SocketIO

# ---------------------------------------------------------------------------
# Audio — voice alert system (replaces buzzer)
# ---------------------------------------------------------------------------
mixer.init()

AUDIO_MILD     = "alert_mild.mp3"
AUDIO_HEAVY    = "alert_heavy.mp3"
AUDIO_CRITICAL = "alert_critical.mp3"

for f in [AUDIO_MILD, AUDIO_HEAVY, AUDIO_CRITICAL]:
    if not os.path.exists(f):
        print(f"[WARNING] Audio file not found: {f}")

_audio_lock = threading.Lock()
_audio_playing = False

def play_alert(filepath):
    """Play a voice alert in a background thread.
    Blocks new clips from starting while one is already playing — no overlap."""
    global _audio_playing

    # If something is already playing, don't interrupt or overlap
    if _audio_playing:
        return

    def _play():
        global _audio_playing
        with _audio_lock:
            if _audio_playing:   # double-check under lock
                return
            _audio_playing = True
            try:
                sound = mixer.Sound(filepath)
                channel = sound.play()
                # Wait for this specific clip to finish
                while channel is not None and channel.get_busy():
                    time.sleep(0.05)
            except Exception as e:
                print(f"[AUDIO ERROR] {e}")
            finally:
                _audio_playing = False

    t = threading.Thread(target=_play, daemon=True)
    t.start()

# ---------------------------------------------------------------------------
# Alerts folder
# ---------------------------------------------------------------------------
os.makedirs("alerts", exist_ok=True)

# ---------------------------------------------------------------------------
# Eye Aspect Ratio
# ---------------------------------------------------------------------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------------------------------------------------------------------
# Head pitch (normalized)
# Neutral ≈ 0°  |  Head DOWN = positive degrees
# ---------------------------------------------------------------------------
def get_pitch(shape_np, w, h):
    model_points = np.array([
        (0.0,    0.0,    0.0),
        (0.0,   -330.0, -65.0),
        (-225.0,  170.0, -135.0),
        ( 225.0,  170.0, -135.0),
        (-150.0, -150.0, -125.0),
        ( 150.0, -150.0, -125.0),
    ], dtype=np.float64)

    image_points = np.array([
        shape_np[30], shape_np[8],
        shape_np[36], shape_np[45],
        shape_np[48], shape_np[54],
    ], dtype=np.float64)

    focal_length  = w
    camera_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        model_points, image_points, camera_matrix, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(
        np.hstack((rmat, tvec))
    )
    pitch = euler[0][0]

    if pitch > 90:
        pitch = 180.0 - pitch
    elif pitch < -90:
        pitch = -180.0 - pitch

    return pitch

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
EAR_THRESH          = 0.25
EAR_CONSEC_FRAMES   = 20    # ~0.6s at 30fps

HEAD_PITCH_THRESH   = 12.0  # degrees down
HEAD_PITCH_FRAMES   = 25    # ~0.8s

FACE_LOST_FRAMES    = 40    # ~1.3s of no face detected

# ---------------------------------------------------------------------------
# Voice alert escalation config
# ---------------------------------------------------------------------------
# Grace period before the FIRST alert plays — confirms it's a real event
ALERT_CONFIRM_SEC        = 2.5
# How long (seconds) to wait after mild alert before escalating to heavy
ESCALATE_TO_HEAVY_SEC    = 7.0
# How long (seconds) to wait after heavy alert before escalating to critical
ESCALATE_TO_CRITICAL_SEC = 7.0
# Cooldown between repeated critical alert plays (seconds)
ALERT_COOLDOWN_SEC       = 10.0

# ---------------------------------------------------------------------------
# dlib
# ---------------------------------------------------------------------------
detect  = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit(1)

time.sleep(1.0)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
ear_flag        = 0
head_flag       = 0
face_lost_count = 0

alert_ear       = False
alert_head      = False

screenshot_ear_taken  = False
screenshot_head_taken = False

# Nod tracking for fatigue bar only
nose_y_history = deque(maxlen=15)
nod_timestamps = deque()
nod_cooldown   = 0
NOD_Y_DROP     = 18
NOD_WINDOW_SEC = 20

current_ear   = 1.0
current_pitch = 0.0
start_time    = time.time()

# ---------------------------------------------------------------------------
# Voice alert state machine
# LEVELS:  0 = no alert  |  1 = mild  |  2 = heavy  |  3 = critical
# ---------------------------------------------------------------------------
voice_level          = 0       # current escalation level
voice_last_play_time = 0.0     # when the last clip started playing
alert_start_time     = 0.0     # when the current alert condition first began
alert_active_prev    = False   # previous frame's alert state

print("[INFO] Running. Press 'q' to quit.")
print(f"[INFO] HEAD_PITCH_THRESH = {HEAD_PITCH_THRESH} deg  |  "
      f"FACE_LOST trigger at {FACE_LOST_FRAMES} frames")
print("[INFO] Voice alerts: alert_mild.mp3 → alert_heavy.mp3 → alert_critical.mp3")

# ---------------------------------------------------------------------------
# Flask + SocketIO live dashboard
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__)) or "."
flask_app = Flask(__name__, template_folder=_HERE)
flask_app.config["SECRET_KEY"] = "drowsiness-monitor"
sio = SocketIO(flask_app, async_mode="threading", cors_allowed_origins="*")

# Shared frame buffer for MJPEG stream
_latest_frame = None
_frame_lock   = threading.Lock()
_running       = True

@flask_app.route("/")
def _dashboard_page():
    return render_template("dashboard.html")

@flask_app.route("/video_feed")
def _video_feed():
    """MJPEG stream of the annotated camera frame."""
    def generate():
        while _running:
            with _frame_lock:
                f = _latest_frame
            if f is not None:
                ok, jpg = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
            time.sleep(0.033)   # ~30 fps cap
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@sio.on('stop')
def _handle_stop():
    global _running
    _running = False
    print("[DASHBOARD] Stop requested from browser.")

def _run_flask():
    sio.run(flask_app, host="127.0.0.1", port=5050,
            use_reloader=False, log_output=False)

print("[DASHBOARD] Starting at http://127.0.0.1:5050")
print("[DASHBOARD] Install deps if needed: pip install flask flask-socketio")
threading.Thread(target=_run_flask, daemon=True).start()

def _open_browser():
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:5050")

threading.Thread(target=_open_browser, daemon=True).start()

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
while _running:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.1)
        continue

    frame = imutils.resize(frame, width=450)
    h, w  = frame.shape[:2]
    gray  = np.ascontiguousarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), dtype=np.uint8)

    subjects   = detect(gray, 0)
    face_found = len(subjects) > 0

    # ── FACE LOST counter ─────────────────────────────────────────────────
    if not face_found:
        face_lost_count += 1
    else:
        face_lost_count = 0

    if face_lost_count >= FACE_LOST_FRAMES:
        alert_head = True
        cv2.putText(frame, "ALERT: HEAD DOWN / FACE LOST", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        if not screenshot_head_taken:
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            cv2.imwrite(f"alerts/head_{ts}.jpg", frame)
            screenshot_head_taken = True

    # ── Per-face processing ───────────────────────────────────────────────
    for subject in subjects:
        shape    = predict(gray, subject)
        shape_np = face_utils.shape_to_np(shape)

        # ── 1. EAR (eyes closed) ─────────────────────────────────────────
        leftEye  = shape_np[lStart:lEnd]
        rightEye = shape_np[rStart:rEnd]
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        current_ear = ear

        cv2.drawContours(frame, [cv2.convexHull(leftEye)],  -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)

        if ear < EAR_THRESH:
            ear_flag += 1
        else:
            ear_flag = 0
            alert_ear = False
            screenshot_ear_taken = False

        if ear_flag >= EAR_CONSEC_FRAMES:
            alert_ear = True
            cv2.putText(frame, "ALERT: EYES CLOSED", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if not screenshot_ear_taken:
                ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                cv2.imwrite(f"alerts/eyes_{ts}.jpg", frame)
                screenshot_ear_taken = True

        # ── 2. HEAD PITCH ─────────────────────────────────────────────────
        pitch = get_pitch(shape_np, w, h)

        if pitch is not None:
            current_pitch = pitch

            color = (0, 0, 255) if pitch > HEAD_PITCH_THRESH else (0, 255, 255)
            cv2.putText(frame, f"Pitch: {pitch:.1f}deg", (10, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            if pitch > HEAD_PITCH_THRESH:
                head_flag += 1
            else:
                head_flag = 0
                if face_lost_count < FACE_LOST_FRAMES:
                    alert_head = False
                    screenshot_head_taken = False

            if head_flag >= HEAD_PITCH_FRAMES:
                alert_head = True
                cv2.putText(frame, "ALERT: HEAD DOWN", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if not screenshot_head_taken:
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    cv2.imwrite(f"alerts/head_{ts}.jpg", frame)
                    screenshot_head_taken = True

        # ── 3. Nod tracking ───────────────────────────────────────────────
        nose_y = float(shape_np[30][1])
        nose_y_history.append(nose_y)

        if nod_cooldown > 0:
            nod_cooldown -= 1
        if len(nose_y_history) == 15:
            avg_y = np.mean(list(nose_y_history)[:-1])
            if (nose_y - avg_y) > NOD_Y_DROP and nod_cooldown == 0:
                nod_timestamps.append(time.time())
                nod_cooldown = 12

        now = time.time()
        while nod_timestamps and (now - nod_timestamps[0]) > NOD_WINDOW_SEC:
            nod_timestamps.popleft()

        cv2.putText(frame, f"EAR: {ear:.2f}", (10, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    # ── Show face detection status ────────────────────────────────────────
    if not face_found:
        cv2.putText(frame, f"No face ({face_lost_count}f)", (10, h - 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 165, 255), 1)

    # =========================================================================
    # VOICE ALERT STATE MACHINE
    # =========================================================================
    any_alert  = alert_ear or alert_head
    now        = time.time()

    # Detect rising edge — alert just started
    if any_alert and not alert_active_prev:
        alert_start_time = now
        voice_level      = 0   # reset escalation on each new alert event

    if any_alert:
        time_in_alert   = now - alert_start_time
        time_since_play = now - voice_last_play_time

        # Critical: face fully lost OR both ear+head firing at same time
        is_critical = (face_lost_count >= FACE_LOST_FRAMES) or \
                      (alert_ear and alert_head)

        # Don't start next escalation level while a clip is still playing
        if not _audio_playing:

            if is_critical and voice_level < 3:
                # Jump straight to critical regardless of confirmation delay
                voice_level = 3
                play_alert(AUDIO_CRITICAL)
                voice_last_play_time = now
                print(f"[VOICE] CRITICAL alert at {datetime.now().strftime('%H:%M:%S')}")

            elif voice_level == 0 and time_in_alert >= ALERT_CONFIRM_SEC:
                # First alert only fires after ALERT_CONFIRM_SEC of sustained drowsiness
                voice_level = 1
                play_alert(AUDIO_MILD)
                voice_last_play_time = now
                print(f"[VOICE] MILD alert at {datetime.now().strftime('%H:%M:%S')}")

            elif voice_level == 1 and time_in_alert >= (ALERT_CONFIRM_SEC + ESCALATE_TO_HEAVY_SEC):
                voice_level = 2
                play_alert(AUDIO_HEAVY)
                voice_last_play_time = now
                print(f"[VOICE] HEAVY alert at {datetime.now().strftime('%H:%M:%S')}")

            elif voice_level == 2 and time_in_alert >= (ALERT_CONFIRM_SEC + ESCALATE_TO_HEAVY_SEC + ESCALATE_TO_CRITICAL_SEC):
                voice_level = 3
                play_alert(AUDIO_CRITICAL)
                voice_last_play_time = now
                print(f"[VOICE] CRITICAL alert at {datetime.now().strftime('%H:%M:%S')}")

            elif voice_level == 3 and time_since_play >= ALERT_COOLDOWN_SEC:
                # Keep repeating critical until driver recovers
                play_alert(AUDIO_CRITICAL)
                voice_last_play_time = now
                print(f"[VOICE] CRITICAL repeated at {datetime.now().strftime('%H:%M:%S')}")

    else:
        # Alert cleared — reset voice state
        if alert_active_prev:
            if voice_level > 0:
                print(f"[VOICE] Alert cleared at {datetime.now().strftime('%H:%M:%S')}")
            voice_level = 0

    alert_active_prev = any_alert
    # =========================================================================

    # ── Red border ────────────────────────────────────────────────────────
    if any_alert:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)

    # ── Session timer ─────────────────────────────────────────────────────
    elapsed = int(time.time() - start_time)
    timer   = f"{elapsed//3600:02d}:{(elapsed%3600)//60:02d}:{elapsed%60:02d}"
    cv2.putText(frame, timer, (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # ── Fatigue score bar ─────────────────────────────────────────────────
    ear_score   = min(40.0, 40.0 * max(0, EAR_THRESH - current_ear) / EAR_THRESH) \
                  if current_ear < EAR_THRESH else 0.0
    pitch_score = min(35.0, 35.0 * (current_pitch - HEAD_PITCH_THRESH) / HEAD_PITCH_THRESH) \
                  if current_pitch > HEAD_PITCH_THRESH else 0.0
    nod_score   = min(25.0, 5.0 * len(nod_timestamps))
    lost_score  = min(25.0, face_lost_count * 0.6)

    fatigue = int(min(100, max(0, ear_score + pitch_score + nod_score + lost_score)))
    bar_w   = 150
    bar_h   = 14
    bar_x   = w - bar_w - 10
    bar_y   = h - 20
    fill_w  = int(bar_w * fatigue / 100)

    bar_color = (0, 200, 0)   if fatigue <= 40 else \
                (0, 165, 255) if fatigue <= 70 else \
                (0, 0, 255)

    cv2.putText(frame, "Fatigue:", (bar_x, bar_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.rectangle(frame, (bar_x, bar_y),
        (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y),
            (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
    cv2.putText(frame, str(fatigue),
        (bar_x + bar_w + 5, bar_y + bar_h - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # ── Voice level indicator (top-right) ─────────────────────────────────
    if any_alert and voice_level > 0:
        level_labels = {1: "VOICE: MILD", 2: "VOICE: HEAVY", 3: "VOICE: CRITICAL"}
        level_colors = {1: (0, 165, 255), 2: (0, 80, 255), 3: (0, 0, 255)}
        label = level_labels.get(voice_level, "")
        color = level_colors.get(voice_level, (255, 255, 255))
        cv2.putText(frame, label, (w - 160, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # ── Emit to dashboard ─────────────────────────────────────────────────
    sio.emit("frame_data", {
        "ear":         round(current_ear, 3),
        "pitch":       round(float(current_pitch), 1),
        "fatigue":     int(fatigue),
        "voice_level": int(voice_level),
        "alert_ear":   bool(alert_ear),
        "alert_head":  bool(alert_head),
        "any_alert":   bool(any_alert),
        "elapsed":     int(elapsed),
        "timestamp":   time.time()
    })

    # ── Push frame to MJPEG buffer ─────────────────────────────────────────
    with _frame_lock:
        _latest_frame = frame.copy()

    # Small sleep — replaces cv2.waitKey(1) timing
    time.sleep(0.01)

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
cap.release()
mixer.quit()
print("[INFO] Done.")