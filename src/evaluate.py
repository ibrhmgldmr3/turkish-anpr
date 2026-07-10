"""Faz 5: Test split uzerinde tespit (mAP) ve Turkce plaka OCR degerlendirme seti
uzerinde karakter/plaka-seviyesi dogruluk raporu uretir.

Kullanim:
    python src/evaluate.py --weights models/yolov8n_plate.pt
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
from rapidfuzz.distance import Levenshtein
from ultralytics import YOLO

from ocr import PlateOCR
from postprocess import validate_and_correct
from preprocessing import enhance_contrast, denoise

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def evaluate_detection(weights_path, data_yaml):
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml), split="test", verbose=False,
        project=str(PROJECT_ROOT / "outputs/predictions"), name="detection_val", exist_ok=True,
    )
    n_params = sum(p.numel() for p in model.model.parameters())

    # tek bir gorsel uzerinde ortalama inference suresi
    test_images = sorted((PROJECT_ROOT / "data/processed/images/test").glob("*.jpg"))[:50]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    times = []
    for path in test_images:
        image = cv2.imread(str(path))
        t0 = time.perf_counter()
        model.predict(image, conf=0.25, verbose=False, device=device)
        times.append((time.perf_counter() - t0) * 1000)

    return {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "n_params": n_params,
        "avg_inference_ms": sum(times) / len(times) if times else None,
        "n_test_images_timed": len(times),
    }


def evaluate_ocr(labels_csv):
    df = pd.read_csv(labels_csv)
    labeled = df[df["ground_truth"].notna() & (df["ground_truth"] != "")].copy()

    ocr = PlateOCR(gpu=torch.cuda.is_available())
    images_dir = labels_csv.parent / "images"

    char_accuracies = []
    n_exact_match = 0
    n_valid_format = 0
    rows = []
    for _, row in labeled.iterrows():
        image = cv2.imread(str(images_dir / row["filename"]))
        image = enhance_contrast(image)
        image = denoise(image)

        raw_text, ocr_conf = ocr.read(image)
        result = validate_and_correct(raw_text)
        predicted = result["plate"] or raw_text

        truth = row["ground_truth"]
        char_sim = 1 - (Levenshtein.distance(predicted, truth) / max(len(truth), 1))
        char_sim = max(0.0, char_sim)
        char_accuracies.append(char_sim)

        is_exact = predicted == truth
        n_exact_match += int(is_exact)
        n_valid_format += int(result["valid"])

        rows.append({
            "filename": row["filename"], "ground_truth": truth, "predicted": predicted,
            "raw_ocr": raw_text, "char_similarity": round(char_sim, 4), "exact_match": is_exact,
        })

    return {
        "n_evaluated": len(labeled),
        "char_level_accuracy": sum(char_accuracies) / len(char_accuracies) if char_accuracies else None,
        "plate_exact_match_accuracy": n_exact_match / len(labeled) if len(labeled) else None,
        "format_valid_rate": n_valid_format / len(labeled) if len(labeled) else None,
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/yolov8n_plate.pt")
    parser.add_argument("--data-yaml", default="data/processed/data.yaml")
    parser.add_argument("--ocr-labels", default="data/raw/ocr_eval/labels.csv")
    parser.add_argument("--output", default="outputs/predictions/comparison.md")
    args = parser.parse_args()

    print("Tespit (detection) degerlendiriliyor...")
    det_metrics = evaluate_detection(PROJECT_ROOT / args.weights, PROJECT_ROOT / args.data_yaml)
    print(json.dumps(det_metrics, indent=2))

    print("\nOCR degerlendiriliyor...")
    ocr_metrics, ocr_rows = evaluate_ocr(PROJECT_ROOT / args.ocr_labels)
    print(json.dumps(ocr_metrics, indent=2))

    lines = [
        "# Degerlendirme Sonuclari",
        "",
        "## Plaka Tespiti (YOLOv8n, test split)",
        "",
        "| mAP50 | mAP50-95 | Parametre | Inference (ms) |",
        "|---|---|---|---|",
        f"| {det_metrics['mAP50']:.4f} | {det_metrics['mAP50_95']:.4f} | "
        f"{det_metrics['n_params']:,} | {det_metrics['avg_inference_ms']:.2f} |",
        "",
        "## OCR + Turkce Post-Processing (ocr_eval etiketli alt kume)",
        "",
        "| Degerlendirilen | Karakter-seviyesi dogruluk | Plaka tam eslesme | Format-gecerli oran |",
        "|---|---|---|---|",
        f"| {ocr_metrics['n_evaluated']} | {ocr_metrics['char_level_accuracy']:.4f} | "
        f"{ocr_metrics['plate_exact_match_accuracy']:.4f} | {ocr_metrics['format_valid_rate']:.4f} |",
    ]
    table = "\n".join(lines)
    print("\n" + table)

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(table + "\n", encoding="utf-8")

    ocr_detail_path = output_path.parent / "ocr_eval_predictions.csv"
    pd.DataFrame(ocr_rows).to_csv(ocr_detail_path, index=False, encoding="utf-8")

    print(f"\nKaydedildi: {output_path}")
    print(f"OCR detay: {ocr_detail_path}")


if __name__ == "__main__":
    main()
