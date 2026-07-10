"""Faz 1: Plaka tespiti veri setini indirir ve YOLO formatina cevirir.

Kaynak: Hugging Face Hub'daki `keremberke/license-plate-object-detection`
(Roboflow "Vehicle Registration Plates" veri setinin auth gerektirmeyen mirror'i,
CC BY 4.0). Roboflow COCO export formatinda (goruntuler + `_annotations.coco.json`)
geliyor; bu script COCO bbox'larini ([x_min, y_min, w, h] piksel) YOLO formatina
([class, x_center, y_center, w, h] normalize) cevirir ve data/processed altina yazar.

Tek sinif (`license_plate`) oldugu icin EDA odak noktasi sinif dengesi degil,
kutu boyutu/oran cesitliligidir (kucuk/uzak plakalar ile buyuk/yakin plakalar
ayni modelde ogrenilmek zorunda).
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "keremberke/license-plate-object-detection"
RAW_DIR = Path("data/raw/detection")
PROCESSED_DIR = Path("data/processed")
SPLITS = ["train", "valid", "test"]
CLASS_NAMES = ["license_plate"]


def download_and_extract(split):
    """HF Hub'dan {split}.zip indirir, data/raw/detection/{split}/ altina acar."""
    zip_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=f"data/{split}.zip")
    out_dir = RAW_DIR / split
    if out_dir.exists() and any(out_dir.iterdir()):
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    return out_dir


def coco_to_yolo_split(split, out_split_name):
    """Bir split'in COCO annotasyonlarini okur, images/labels/{out_split_name} altina YOLO formatinda yazar."""
    raw_split_dir = RAW_DIR / split
    coco_path = raw_split_dir / "_annotations.coco.json"
    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    images_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    img_out_dir = PROCESSED_DIR / "images" / out_split_name
    lbl_out_dir = PROCESSED_DIR / "labels" / out_split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    box_stats = []
    n_no_box = 0
    for image_id, img_info in images_by_id.items():
        file_name = img_info["file_name"]
        width, height = img_info["width"], img_info["height"]
        src_img = raw_split_dir / file_name
        if not src_img.exists():
            continue
        shutil.copy2(src_img, img_out_dir / file_name)

        anns = anns_by_image.get(image_id, [])
        if not anns:
            n_no_box += 1
        label_lines = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            label_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
            box_stats.append({
                "w_norm": w_norm, "h_norm": h_norm,
                "area_norm": w_norm * h_norm,
                "aspect_ratio": w / h if h > 0 else 0.0,
            })

        label_path = lbl_out_dir / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(label_lines), encoding="utf-8")

    return {
        "n_images": len(images_by_id),
        "n_boxes": len(box_stats),
        "n_images_without_box": n_no_box,
        "box_stats": box_stats,
    }


def write_data_yaml():
    yaml_path = PROCESSED_DIR / "data.yaml"
    content = (
        f"path: {PROCESSED_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/valid\n"
        f"test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def summarize_box_stats(box_stats):
    if not box_stats:
        return {}
    ws = [b["w_norm"] for b in box_stats]
    hs = [b["h_norm"] for b in box_stats]
    areas = [b["area_norm"] for b in box_stats]
    aspects = [b["aspect_ratio"] for b in box_stats]

    def stat(vals):
        return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}

    return {
        "n_boxes": len(box_stats),
        "width_norm": stat(ws),
        "height_norm": stat(hs),
        "area_norm": stat(areas),
        "aspect_ratio": stat(aspects),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    split_map = {"train": "train", "valid": "valid", "test": "test"}

    stats = {"counts": {}, "box_stats_summary": {}}
    for split in SPLITS:
        print(f"[{split}] indiriliyor / aciliyor...")
        download_and_extract(split)
        print(f"[{split}] YOLO formatina cevriliyor...")
        result = coco_to_yolo_split(split, split_map[split])
        stats["counts"][split] = {
            "n_images": result["n_images"],
            "n_boxes": result["n_boxes"],
            "n_images_without_box": result["n_images_without_box"],
        }
        stats["box_stats_summary"][split] = summarize_box_stats(result["box_stats"])
        print(f"[{split}] {result['n_images']} goruntu, {result['n_boxes']} kutu "
              f"({result['n_images_without_box']} goruntude kutu yok)")

    yaml_path = write_data_yaml()

    stats_path = PROCESSED_DIR / "eda_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\ndata.yaml yazildi: {yaml_path}")
    print(f"EDA istatistikleri yazildi: {stats_path}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
