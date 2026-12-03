import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import serial
import time

# --- CONFIGURATION ---
SERIAL_PORT = 'COM3'  # Match your Arduino COM port
BAUD_RATE = 9600
OWNER_IMAGE = 'owner.jpg'
HAND_MODEL = 'hand_landmarker.task'
FACE_DET_MODEL = 'face_detection_yunet_2023mar.onnx'
FACE_REC_MODEL = 'face_recognition_sface_2021dec.onnx'
COSINE_THRESHOLD = 0.40  # >= 0.363 is considered a match by SFace

# --- SERIAL SETUP ---
arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)

# --- FACE DETECTOR & RECOGNIZER SETUP ---
face_detector = cv2.FaceDetectorYN.create(FACE_DET_MODEL, "", (320, 320), 0.8, 0.3, 5000)
face_recognizer = cv2.FaceRecognizerSF.create(FACE_REC_MODEL, "")

# Extract reference embedding from owner.jpg
owner_img = cv2.imread(OWNER_IMAGE)
if owner_img is None:
    raise FileNotFoundError("owner.jpg not found. Run register_face.py first!")

face_detector.setInputSize((owner_img.shape[1], owner_img.shape[0]))
_, owner_faces = face_detector.detect(owner_img)
if owner_faces is None:
    raise RuntimeError("No face detected in owner.jpg. Re-run register_face.py in better lighting.")

owner_aligned = face_recognizer.alignCrop(owner_img, owner_faces[0])
owner_feature = face_recognizer.feature(owner_aligned)

# --- MEDIAPIPE HAND LANDMARKER SETUP ---
base_options = python.BaseOptions(model_asset_path=HAND_MODEL)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
hand_detector = vision.HandLandmarker.create_from_options(options)

FINGER_TIPS = [8, 12, 16, 20]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

unlocked = False
last_sent = -1
cap = cv2.VideoCapture(0)

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # ==========================================
        # STAGE 1: FACE ID AUTHENTICATION (LOCKED)
        # ==========================================
        if not unlocked:
            face_detector.setInputSize((w, h))
            _, faces = face_detector.detect(frame)

            cv2.putText(frame, "STATUS: LOCKED - Scan Face ID", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            if faces is not None:
                for face in faces:
                    x, y, fw, fh = map(int, face[:4])
                    aligned = face_recognizer.alignCrop(frame, face)
                    feature = face_recognizer.feature(aligned)
                    score = face_recognizer.match(owner_feature, feature, cv2.FaceRecognizerSF_FR_COSINE)

                    if score >= COSINE_THRESHOLD:
                        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
                        cv2.putText(frame, f"Welcome! ({score:.2f})", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        unlocked = True
                    else:
                        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 0, 255), 2)
                        cv2.putText(frame, f"Unknown ({score:.2f})", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # ==========================================
        # STAGE 2: HAND GESTURE LED CONTROL (UNLOCKED)
        # ==========================================
        else:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = hand_detector.detect(mp_image)

            finger_count = 0
            if detection_result.hand_landmarks:
                landmarks = detection_result.hand_landmarks[0]

                for tip_id in FINGER_TIPS:
                    if landmarks[tip_id].y < landmarks[tip_id - 2].y:
                        finger_count += 1

                for start_idx, end_idx in HAND_CONNECTIONS:
                    x1, y1 = int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h)
                    x2, y2 = int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            if finger_count != last_sent:
                arduino.write(str(finger_count).encode())
                last_sent = finger_count

            cv2.putText(frame, f"UNLOCKED | LEDs: {finger_count} ('L' to lock)", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

        cv2.imshow("Smart Face ID + Hand LED Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('l') and unlocked:
            unlocked = False
            arduino.write(b'0')
            last_sent = 0
        elif key == ord('q'):
            break

finally:
    arduino.write(b'0')
    arduino.close()
    hand_detector.close()
    cap.release()
    cv2.destroyAllWindows()