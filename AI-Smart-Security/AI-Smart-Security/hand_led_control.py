import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import serial
import time

# --- CONFIGURATION ---
SERIAL_PORT = 'COM3'  # Change to match your Arduino's COM port
BAUD_RATE = 9600
MODEL_PATH = 'hand_landmarker.task'

# Initialize Serial connection
arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)  # Wait for Arduino reset

# Initialize MediaPipe HandLandmarker (Tasks API)
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

# Landmark IDs for Index, Middle, Ring, and Pinky tips
FINGER_TIPS = [8, 12, 16, 20]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm base
]

last_sent = -1
cap = cv2.VideoCapture(0)

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        detection_result = detector.detect(mp_image)
        finger_count = 0

        if detection_result.hand_landmarks:
            landmarks = detection_result.hand_landmarks[0]

            # Count raised fingers (Index, Middle, Ring, Pinky)
            for tip_id in FINGER_TIPS:
                if landmarks[tip_id].y < landmarks[tip_id - 2].y:
                    finger_count += 1

            # Draw landmarks & skeleton on frame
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

        cv2.putText(frame, f"LEDs Active: {finger_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imshow("Hand Gesture LED Control", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    arduino.write(b'0')
    arduino.close()
    detector.close()
    cap.release()
    cv2.destroyAllWindows()