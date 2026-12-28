"""Webcam faces with a gender overlay.

Pipeline:
1. Grab a frame
2. Detect faces (MediaPipe BlazeFace)
3. Crop each face and run InsightFace genderage.onnx
4. Draw "gay gay gay" on male faces and "pretty" on female faces

Gender models are a noisy binary guess, not identity. Press q to quit.
"""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions, RunningMode

face_model_path = Path(__file__).parent / "models" / "blaze_face_short_range.tflite"
gender_model_path = Path(__file__).parent / "models" / "genderage.onnx"

if not face_model_path.exists():
    raise SystemExit(f"Missing model file: {face_model_path}")
if not gender_model_path.exists():
    raise SystemExit(f"Missing model file: {gender_model_path}")

GENDER_INPUT = 96
MALE_LABEL = "gay gay gay"
FEMALE_LABEL = "pretty"


def crop_face(frame: np.ndarray, origin_x: int, origin_y: int, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    pad = int(max(width, height) * 0.25)
    x1 = max(0, origin_x - pad)
    y1 = max(0, origin_y - pad)
    x2 = min(w, origin_x + width + pad)
    y2 = min(h, origin_y + height + pad)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((GENDER_INPUT, GENDER_INPUT, 3), dtype=np.uint8)
    return crop


def predict_male(net: cv2.dnn.Net, face_bgr: np.ndarray) -> bool:
    """InsightFace genderage: output[0:2] is female/male scores, 1 = male."""
    blob = cv2.dnn.blobFromImage(
        face_bgr,
        scalefactor=1.0,
        size=(GENDER_INPUT, GENDER_INPUT),
        mean=(0.0, 0.0, 0.0),
        swapRB=True,
        crop=False,
    )
    net.setInput(blob)
    pred = net.forward().reshape(-1)
    return int(np.argmax(pred[:2])) == 1


def draw_label(frame: np.ndarray, text: str, x: int, y: int, w: int, h: int, color: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, min(w / 220.0, 1.4))
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    tx = x + max(0, (w - tw) // 2)
    ty = max(th + 8, y + th + 8)
    cv2.rectangle(
        frame,
        (tx - 4, ty - th - 6),
        (tx + tw + 4, ty + baseline + 4),
        color,
        -1,
    )
    cv2.putText(frame, text, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def main() -> None:
    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(face_model_path)),
        running_mode=RunningMode.IMAGE,
        min_detection_confidence=0.5,
        min_suppression_threshold=0.3,
    )
    gender_net = cv2.dnn.readNetFromONNX(str(gender_model_path))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open camera 0.")

    print("Gender labels running. Press q in the video window to quit.")

    with FaceDetector.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera stream.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            for detection in result.detections:
                box = detection.bounding_box
                x, y, w, h = box.origin_x, box.origin_y, box.width, box.height
                face = crop_face(frame, x, y, w, h)
                if predict_male(gender_net, face):
                    draw_label(frame, MALE_LABEL, x, y, w, h, (255, 80, 180))
                else:
                    draw_label(frame, FEMALE_LABEL, x, y, w, h, (80, 180, 255))

            cv2.putText(
                frame,
                f"faces: {len(result.detections)}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.imshow("gender labels", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
