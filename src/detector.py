"""Faz 2: config'ten okuyarak YOLOv8 plaka tespiti fine-tune.

Kullanim:
    python src/detector.py --config configs/yolov8n_plate.yaml
"""
import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path):
    with open(PROJECT_ROOT / config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(config):
    model = YOLO(config["model"]["base_weights"])
    run_name = config["model"]["name"]

    results = model.train(
        data=str(PROJECT_ROOT / config["data"]["data_yaml"]),
        epochs=config["train"]["epochs"],
        imgsz=config["train"]["imgsz"],
        batch=config["train"]["batch"],
        patience=config["train"]["patience"],
        seed=config["train"]["seed"],
        device=config["train"]["device"],
        workers=config["train"].get("workers", 0),
        project=str(PROJECT_ROOT / config["output"]["project"]),
        name=run_name,
        exist_ok=True,
    )

    run_dir = Path(results.save_dir)
    best_weights = run_dir / "weights" / "best.pt"

    weights_dir = PROJECT_ROOT / config["output"]["weights_dir"]
    weights_dir.mkdir(parents=True, exist_ok=True)
    dest = weights_dir / f"{run_name}.pt"
    shutil.copy2(best_weights, dest)

    print(f"\nEgitim tamamlandi. En iyi agirliklar: {dest}")
    return dest


def load_detector(weights_path):
    return YOLO(str(weights_path))


def detect(model, source, conf=0.25):
    """Tek bir goruntu/dizi uzerinde tahmin yapar, ultralytics Results listesi doner."""
    return model.predict(source=source, conf=conf, verbose=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
