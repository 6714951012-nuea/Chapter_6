"""
Chapter 6 Homework - Open-Vocabulary Object Detection ("detect anything you type")
Model: OWL-ViT (google/owlvit-base-patch32)

Usage:
    python app.py --queries "a cup,a phone,a pen"     # webcam
    python app.py --image photo.jpg --queries "a cat,a sofa"

Keys (webcam mode): q = quit | s = save screenshot | n = type new queries in the terminal
"""
import argparse
import os
import time

import cv2
import torch
from PIL import Image
from transformers import OwlViTForObjectDetection, OwlViTProcessor

MODEL_ID = "google/owlvit-base-patch32"
THRESHOLD = 0.15  # OWL-ViT scores are lower than typical detectors


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device} ... (first run downloads the model)")
    processor = OwlViTProcessor.from_pretrained(MODEL_ID)
    model = OwlViTForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model, device


def parse_queries(text):
    return [q.strip() for q in text.split(",") if q.strip()]


@torch.no_grad()
def detect(processor, model, device, bgr_frame, queries, threshold):
    h, w = bgr_frame.shape[:2]
    image = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
    inputs = processor(text=[queries], images=image, return_tensors="pt").to(device)
    outputs = model(**inputs)
    target_sizes = torch.tensor([[h, w]], device=device)
    # newer transformers renamed this method; support both
    if hasattr(processor, "post_process_grounded_object_detection"):
        results = processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )[0]
    else:
        results = processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )[0]
    detections = []
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        x1, y1, x2, y2 = [int(v) for v in box.tolist()]
        detections.append((x1, y1, x2, y2, float(score), queries[int(label)]))
    return detections


def draw(frame, detections):
    for x1, y1, x2, y2, score, name in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{name}: {score:.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return frame


def run_image(processor, model, device, path, queries):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Cannot read image: {path}")
    frame = draw(frame, detect(processor, model, device, frame, queries, THRESHOLD))
    os.makedirs("screenshots", exist_ok=True)
    out = os.path.join("screenshots", "result_image.png")
    cv2.imwrite(out, frame)
    print(f"Saved {out}")
    cv2.imshow("OWL-ViT (any key to close)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(processor, model, device, camera_index, queries):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera_index}")
    os.makedirs("screenshots", exist_ok=True)

    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = draw(frame, detect(processor, model, device, frame, queries, THRESHOLD))

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"{fps:.1f} FPS | looking for: {', '.join(queries)}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.imshow("OWL-ViT - q quit, s save, n new queries", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = os.path.join("screenshots", f"capture_{int(now)}.png")
            cv2.imwrite(name, frame)
            print(f"Saved {name}")
        if key == ord("n"):
            new = parse_queries(input("New queries (comma separated): "))
            if new:
                queries = new

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Open-vocabulary detection with OWL-ViT")
    parser.add_argument("--queries", default="a person,a cup,a phone",
                        help='comma-separated text, e.g. "a cup,a pen"')
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--image", type=str, help="run on one image instead of the webcam")
    args = parser.parse_args()

    queries = parse_queries(args.queries)
    processor, model, device = load_model()
    if args.image:
        run_image(processor, model, device, args.image, queries)
    else:
        run_webcam(processor, model, device, args.camera, queries)


if __name__ == "__main__":
    main()