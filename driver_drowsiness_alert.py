import cv2
import numpy as np
import mediapipe as mp
import time
import os
import threading
import platform

try:
    import pygame
except Exception:
    pygame = None

VEHICLE_NUMBER = "KA01AB1234"
DUMMY_POLICE_NUMBER = "+91-9865471727"  # dummy for testing

# Path to alert in the SAME folder as this script
ALERT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alert.mp3")

# ---------------- Audio helpers ---------------- #
class AlertPlayer:
    def __init__(self, alert_path: str):
        self.alert_path = alert_path
        self.enabled = False
        self.using_mp3 = False
        self.lock = threading.Lock()

        # Try init pygame
        if pygame is not None:
            try:
                pygame.mixer.init()
                self.enabled = True
                if os.path.exists(self.alert_path):
                    self.using_mp3 = True
                else:
                    self.using_mp3 = False
                    print(f"[WARN] alert.mp3 not found at {self.alert_path}. Will use beep fallback.")
            except Exception as e:
                print("[WARN] pygame mixer init failed:", e)
                self.enabled = False

    def play(self, volume: float = 0.6, loop: bool = True):
        with self.lock:
            if self.enabled and self.using_mp3:
                try:
                    if not pygame.mixer.music.get_busy():
                        pygame.mixer.music.load(self.alert_path)
                        pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))
                        pygame.mixer.music.play(-1 if loop else 0)
                    else:
                        pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))
                except Exception as e:
                    print("[WARN] Failed to play mp3, using beep fallback:", e)
                    self._beep_async()
            else:
                self._beep_async()

    def stop(self):
        with self.lock:
            if pygame is not None:
                try:
                    pygame.mixer.music.stop()
                except Exception:
                    pass

    def _beep_async(self):
        # Minimal fallback for Windows; no-op elsewhere
        if platform.system() == "Windows":
            import winsound
            def _run():
                for _ in range(3):
                    winsound.Beep(1500, 300)
                    time.sleep(0.1)
            threading.Thread(target=_run, daemon=True).start()
        else:
            # As a last resort, just print (non-blocking)
            def _run():
                print("\a")  # terminal bell
            threading.Thread(target=_run, daemon=True).start()


alert_player = AlertPlayer(ALERT_PATH)

# ---------------- Drowsiness via EAR (MediaPipe Face Mesh) ---------------- #
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,            # enables iris landmarks; improves eye region accuracy
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Mediapipe eye landmarks (6 points for EAR)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]   # p1,p2,p3,p4,p5,p6
LEFT_EYE  = [362, 385, 387, 263, 373, 380]


def _pt(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    p1 = _pt(landmarks, eye_indices[0], w, h)
    p2 = _pt(landmarks, eye_indices[1], w, h)
    p3 = _pt(landmarks, eye_indices[2], w, h)
    p4 = _pt(landmarks, eye_indices[3], w, h)
    p5 = _pt(landmarks, eye_indices[4], w, h)
    p6 = _pt(landmarks, eye_indices[5], w, h)
    # (|p2-p6| + |p3-p5|) / (2*|p1-p4|)
    vert = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horiz = 2.0 * (np.linalg.norm(p1 - p4) + 1e-6)
    return float(vert / horiz)


from collections import deque

# Hysteresis thresholds (tune if needed)
EAR_DROWSY = 0.21   # below -> consider eyes closed
EAR_WAKE   = 0.24   # above -> consider eyes open (hysteresis to avoid flicker)
SMOOTH_N   = 10     # moving average window for EAR

# Timing (in seconds) for escalation stages from the start of drowsiness
STAGE1_SEC = 1.5    # start normal alert
STAGE2_SEC = 3.5    # increase volume
STAGE3_SEC = 7.0    # notify police (dummy)

# --------------- Utilities --------------- #
class DrowsinessState:
    IDLE = 0
    STAGE1 = 1
    STAGE2 = 2
    STAGE3 = 3


def send_alert_to_police(vehicle_number: str):
    # Dummy message; replace with real SMS/email API if needed
    msg = f"[DUMMY] Alerting police {DUMMY_POLICE_NUMBER}: Driver of vehicle {vehicle_number} appears unresponsive."
    print(msg)


# --------------- Main loop --------------- #
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

ear_buffer = deque(maxlen=SMOOTH_N)
state = DrowsinessState.IDLE

drowsy_start_time = None
last_volume = 0.0

FONT = cv2.FONT_HERSHEY_SIMPLEX

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]

        # Process with MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        face_found = False
        ear = None
        if result.multi_face_landmarks:
            face_found = True
            landmarks = result.multi_face_landmarks[0].landmark
            ear_r = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            ear_l = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            ear = (ear_l + ear_r) / 2.0
            ear_buffer.append(ear)

        # Use smoothed EAR if available
        ear_smoothed = float(np.mean(ear_buffer)) if ear_buffer else None

        now = time.monotonic()

        # Decide awake/drowsy with hysteresis + timing
        if ear_smoothed is None or not face_found:
            # If face not found, be conservative: reset alerts
            alert_player.stop()
            state = DrowsinessState.IDLE
            drowsy_start_time = None
        else:
            if drowsy_start_time is None:
                # Start drowsy timer only if below threshold
                if ear_smoothed < EAR_DROWSY:
                    drowsy_start_time = now
                    state = DrowsinessState.IDLE
            else:
                # If EAR goes above wake threshold, reset
                if ear_smoothed > EAR_WAKE:
                    alert_player.stop()
                    state = DrowsinessState.IDLE
                    drowsy_start_time = None
                else:
                    # Still drowsy: escalate by elapsed time
                    elapsed = now - drowsy_start_time
                    if elapsed >= STAGE3_SEC and state < DrowsinessState.STAGE3:
                        send_alert_to_police(VEHICLE_NUMBER)
                        state = DrowsinessState.STAGE3
                        alert_player.play(volume=1.0, loop=True)
                        last_volume = 1.0
                    elif elapsed >= STAGE2_SEC and state < DrowsinessState.STAGE2:
                        state = DrowsinessState.STAGE2
                        alert_player.play(volume=1.0, loop=True)
                        last_volume = 1.0
                    elif elapsed >= STAGE1_SEC and state < DrowsinessState.STAGE1:
                        state = DrowsinessState.STAGE1
                        alert_player.play(volume=0.6, loop=True)
                        last_volume = 0.6

        # HUD / overlay
        disp = cv2.flip(frame, 1)  # user-friendly mirror view
        status_text = {
            DrowsinessState.IDLE: "ATTENTIVE",
            DrowsinessState.STAGE1: "DROWSY - ALERT",
            DrowsinessState.STAGE2: "DROWSY - LOUD ALERT",
            DrowsinessState.STAGE3: "DROWSY - POLICE NOTIFIED (DUMMY)",
        }[state]

        color = (0, 200, 0) if state == DrowsinessState.IDLE else (0, 165, 255) if state == DrowsinessState.STAGE1 else (0, 140, 255) if state == DrowsinessState.STAGE2 else (0, 0, 255)

        cv2.putText(disp, f"Status: {status_text}", (20, 30), FONT, 0.7, color, 2, cv2.LINE_AA)
        if ear_smoothed is not None:
            cv2.putText(disp, f"EAR: {ear_smoothed:.3f}", (20, 60), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(disp, f"Vehicle: {VEHICLE_NUMBER}", (20, 90), FONT, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        if not os.path.exists(ALERT_PATH):
            cv2.putText(disp, "Using beep fallback (alert.mp3 not found)", (20, 120), FONT, 0.6, (50, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Driver Monitoring", disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    alert_player.stop()
    cap.release()
    cv2.destroyAllWindows()
