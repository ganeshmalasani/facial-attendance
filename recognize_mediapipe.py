import cv2
import numpy as np
import mediapipe as mp
import json
import time

# --- Load LBPH Recognizer and Label Map ---
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read("trainer.yml")
with open("label_map.json") as f:
    label_map = json.load(f)
label_map = {int(k): v for k, v in label_map.items()}

# --- Init MediaPipe Face Mesh ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                  refine_landmarks=True, min_detection_confidence=0.5)

# --- Eye indices in MediaPipe (right and left eye) ---
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

def eye_aspect_ratio(landmarks, eye_points):
    a = np.linalg.norm(landmarks[eye_points[1]] - landmarks[eye_points[5]])
    b = np.linalg.norm(landmarks[eye_points[2]] - landmarks[eye_points[4]])
    c = np.linalg.norm(landmarks[eye_points[0]] - landmarks[eye_points[3]])
    return (a + b) / (2.0 * c)

# Thresholds and flags
EYE_AR_THRESH = 0.23
EYE_AR_CONSEC_FRAMES = 3
COUNTER = 0
last_blink_time = 0
BLINK_TIMEOUT = 5  # seconds of grace after last blink

# Start Webcam
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)
    LIVE = False

    if results.multi_face_landmarks:
        mesh = results.multi_face_landmarks[0]
        landmarks = np.array([(p.x * w, p.y * h) for p in mesh.landmark])

        leftEAR = eye_aspect_ratio(landmarks, LEFT_EYE)
        rightEAR = eye_aspect_ratio(landmarks, RIGHT_EYE)
        ear = (leftEAR + rightEAR) / 2.0

        if ear < EYE_AR_THRESH:
            COUNTER += 1
        else:
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                last_blink_time = time.time()
            COUNTER = 0

        # Check liveness based on recent blink
        if time.time() - last_blink_time <= BLINK_TIMEOUT:
            LIVE = True

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w_box, h_box) in faces:
        face = gray[y:y+h_box, x:x+w_box]
        face = cv2.resize(face, (150, 150))
        label_id, confidence = face_recognizer.predict(face)

        if confidence < 60 and LIVE:
            name = label_map.get(label_id, "Unknown")
            text = f"{name} (LIVE)"
            color = (0, 255, 0)
        else:
            text = "Spoofing/Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w_box, y+h_box), color, 2)
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show time remaining for liveness
    remaining = max(0, round(BLINK_TIMEOUT - (time.time() - last_blink_time), 1))
    cv2.putText(frame, f"Liveness Timeout: {remaining}s", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

    cv2.imshow("LBPH + Liveness (MediaPipe)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
