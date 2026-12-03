import cv2

cap = cv2.VideoCapture(0)
print("Look at the camera and press 's' to save your Face ID, or 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    cv2.putText(frame, "Press 'S' to register Face ID", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    cv2.imshow("Register Face ID", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite("owner.jpg", frame)
        print("Saved owner.jpg successfully!")
        break
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()