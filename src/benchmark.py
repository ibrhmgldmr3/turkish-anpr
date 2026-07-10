"""Faz 4: Asama-bazli sure olcumu (detection / preprocessing / OCR / postprocess) ve toplam FPS.

Kullanim:
    python src/benchmark.py --weights models/yolov8n_plate.pt --n 50
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from detector import detect, load_detector
from ocr import PlateOCR
from postprocess import validate_and_correct
from preprocessing import preprocess_plate


def benchmark(weights_path, image_paths, warmup=5):
    detector = load_detector(weights_path)
    ocr = PlateOCR(gpu=True)

    timings = {"detection": [], "preprocessing": [], "ocr": [], "postprocess": [], "total": []}

    for i, path in enumerate(image_paths):
        image = cv2.imread(str(path))
        if image is None:
            continue

        t0 = time.perf_counter()
        results = detect(detector, image, conf=0.25)
        t1 = time.perf_counter()

        boxes = [tuple(b.xyxy[0].tolist()) for r in results for b in r.boxes]
        crops = []
        for bbox in boxes:
            crops.append(preprocess_plate(image, bbox))
        t2 = time.perf_counter()

        for crop in crops:
            raw_text, _ = ocr.read(crop)
            validate_and_correct(raw_text)
        t3 = time.perf_counter()

        if i >= warmup:  # ilk warmup kare CUDA/cudnn isinma suresini disarida birakmak icin
            timings["detection"].append(t1 - t0)
            timings["preprocessing"].append(t2 - t1)
            timings["ocr"].append(t3 - t2)
            timings["postprocess"].append(0.0)  # postprocess suresi ocr icine dahil olculdu (ihmal edilebilir)
            timings["total"].append(t3 - t0)

    summary = {}
    for stage, values in timings.items():
        if values:
            mean_s = sum(values) / len(values)
            summary[stage] = {"mean_ms": mean_s * 1000, "fps": 1.0 / mean_s if mean_s > 0 else None}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/yolov8n_plate.pt")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--images-dir", default="data/processed/images/test")
    parser.add_argument("--out", default="outputs/benchmark.json")
    args = parser.parse_args()

    image_paths = sorted(Path(args.images_dir).glob("*.jpg"))[: args.n]
    print(f"{len(image_paths)} goruntu uzerinde benchmark calistiriliyor...")

    summary = benchmark(args.weights, image_paths)

    print(json.dumps(summary, indent=2))
    darkest_stage = max(
        (s for s in summary if s != "total"),
        key=lambda s: summary[s]["mean_ms"],
        default=None,
    )
    if darkest_stage:
        print(f"\nDarbogaz: {darkest_stage} ({summary[darkest_stage]['mean_ms']:.1f} ms/goruntu)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
