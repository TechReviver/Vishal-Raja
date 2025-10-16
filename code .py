import cv2
import mediapipe as mp
import time
import threading
import winsound
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# ------------- Mediapipe Setup -------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def euclidean(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

def get_EAR(landmarks, eye_indices, shape):
    eye = [landmarks[i] for i in eye_indices]
    eye = [(int(p.x * shape[1]), int(p.y * shape[0])) for p in eye]
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ------------- Volume Control -------------------
def set_volume(level):  # level: 0.0 to 1.0
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))
    volume.SetMasterVolumeLevelScalar(level, None)

# ------------- Alert System -------------------
alert_playing = False

def play_alert():
    global alert_playing
    alert_playing = True
    winsound.PlaySound("alert.mp3", winsound.SND_FILENAME)
    alert_playing = False

def send_fake_sms():
    print("\n🚨 SMS sent to POLICE: Driver is unresponsive!\n")

# ------------- Main Loop -------------------
cap = cv2.VideoCapture(0)
CLOSED_EYES_DURATION = 3  # seconds
EAR_THRESHOLD = 0.21

start_time = None
alert_level = 0

print("🚗 Driver Drowsiness Detection System Started.")

while cap.isOpened():
    success, frame = cap.read()
    frame = cv2.flip(frame, 1) #mirror image solve
    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            EAR_LEFT = get_EAR(face_landmarks.landmark, LEFT_EYE, frame.shape)
            EAR_RIGHT = get_EAR(face_landmarks.landmark, RIGHT_EYE, frame.shape)
            EAR = (EAR_LEFT + EAR_RIGHT) / 2.0

            if EAR < EAR_THRESHOLD:
                if start_time is None:
                    start_time = time.time()
                elif time.time() - start_time >= CLOSED_EYES_DURATION:
                    if not alert_playing:
                        print("⚠️ Drowsiness Detected!")
                        t = threading.Thread(target=play_alert)
                        t.start()
                        alert_level += 1

                        if alert_level == 1:
                            set_volume(0.5)
                        elif alert_level == 2:
                            set_volume(0.8)
                        elif alert_level >= 3:
                            send_fake_sms()
            else:
                start_time = None
                alert_level = 0

    # Show alert on frame
    if alert_level >= 1:
        cv2.putText(frame, "WAKE UP! EYES CLOSED!", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Driver Assistant", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
