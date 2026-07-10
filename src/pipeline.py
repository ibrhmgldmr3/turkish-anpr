"""Faz 4: Uctan uca ANPR pipeline - goruntu -> plaka kutulari + okunan metin.

Zincir: YOLOv8 tespiti -> kirpma/on isleme (deskew, CLAHE, denoise) -> EasyOCR
-> Turkce format dogrulama/duzeltme.
"""
from dataclasses import dataclass

import cv2

from detector import load_detector, detect
from ocr import PlateOCR
from postprocess import validate_and_correct
from preprocessing import preprocess_plate


@dataclass
class PlateResult:
    bbox_xyxy: tuple
    det_conf: float
    raw_text: str
    ocr_conf: float
    plate: str | None
    valid: bool
    corrected: bool


class ANPRPipeline:
    def __init__(self, weights_path, det_conf=0.25, gpu=True):
        self.detector = load_detector(weights_path)
        self.ocr = PlateOCR(gpu=gpu)
        self.det_conf = det_conf

    def run(self, image):
        """image: BGR numpy array (cv2.imread ciktisi). PlateResult listesi doner."""
        results = detect(self.detector, image, conf=self.det_conf)
        plates = []
        for r in results:
            for box in r.boxes:
                bbox = tuple(box.xyxy[0].tolist())
                det_conf = float(box.conf[0])

                crop = preprocess_plate(image, bbox)
                raw_text, ocr_conf = self.ocr.read(crop)
                pp = validate_and_correct(raw_text)

                plates.append(PlateResult(
                    bbox_xyxy=bbox,
                    det_conf=det_conf,
                    raw_text=raw_text,
                    ocr_conf=ocr_conf,
                    plate=pp["plate"],
                    valid=pp["valid"],
                    corrected=pp["corrected"],
                ))
        return plates

    def run_and_draw(self, image):
        """run()'i cagirir ve kutu+metin cizili bir goruntu kopyasi doner."""
        plates = self.run(image)
        annotated = image.copy()
        for p in plates:
            x1, y1, x2, y2 = (int(v) for v in p.bbox_xyxy)
            color = (0, 200, 0) if p.valid else (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = p.plate if p.valid else (p.raw_text or "?")
            cv2.putText(annotated, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return annotated, plates


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/yolov8n_plate.pt")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="outputs/predictions/pipeline_demo.jpg")
    args = parser.parse_args()

    pipeline = ANPRPipeline(args.weights)
    image = cv2.imread(args.image)
    annotated, plates = pipeline.run_and_draw(image)

    for p in plates:
        print(p)

    cv2.imwrite(args.out, annotated)
    print(f"Kaydedildi: {args.out}")
