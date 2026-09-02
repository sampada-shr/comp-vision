"""OpenCV basics: capture webcam frames, convert color, show a window.

Press q to quit.
"""

import cv2

# 0 is usually the built-in webcam. Try 1 if you have a USB camera.
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open camera 0. Close other apps using it, or try VideoCapture(1).")

print("Webcam is running. Press q in the video window to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Lost the camera stream.")
        break

    # OpenCV reads BGR. Many models (including MediaPipe) want RGB.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Simple pixel operation: grayscale copy in a second window.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cv2.imshow("webcam (BGR)", frame)
    cv2.imshow("grayscale", gray)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
