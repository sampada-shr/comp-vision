from pathlib import Path

import cv2
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

MODEL_PATH = Path(__file__).parent / "cv_basics" / "models" / "hand_landmarker.task"

cap = cv2.VideoCapture(0)
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
)
hands = HandLandmarker.create_from_options(options)

while True:
    success, img = cap.read()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    cv2.imshow("Image", img)
    cv2.waitKey(1)
