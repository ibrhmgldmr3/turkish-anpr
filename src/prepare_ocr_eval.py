"""Faz 1: Turkce plaka OCR degerlendirme seti hazirlar.

Kaynak: Hugging Face Hub'daki `ahmetyaylalioglu/license_plates` (1956 adet zaten
kirpilmis, gercek Turk plakasi goruntusu, etiketsiz). Bu script:
  1. Sabit tohumla rastgele bir orneklem indirir (data/raw/ocr_eval/images/),
  2. Her goruntu uzerinde EasyOCR ile bir on-tahmin calistirir,
  3. Tahmin, Turkce plaka formatina (il kodu + harf/rakam kombinasyonu) uyuyorsa
     yuksek-guven esigiyle otomatik "ground_truth" olarak kabul eder,
  4. Uymayan/dusuk-guvenli satirlari `needs_review=True` olarak isaretler.

Boylece elle etiketleme yuku, sadece OCR'in zaten dogru okudugu ama format-disi
gorunen ya da dusuk guvenli satirlarla sinirlanir (tamamen sifirdan elle okumak
yerine yari-otomatik etiketleme).
"""
import argparse
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

from postprocess import validate_and_correct

REPO_ID = "ahmetyaylalioglu/license_plates"
RAW_DIR = Path("data/raw/ocr_eval")
IMAGES_DIR = RAW_DIR / "images"
SAMPLE_N = 150
SEED = 42
AUTO_ACCEPT_CONF = 0.85
AUTO_ACCEPT_MAX_CORRECTIONS = 1  # 2+ karakter duzeltmesi gerektiren eslesme tesadufi olabilir


def sample_filenames(n, seed):
    files = list_repo_files(REPO_ID, repo_type="dataset")
    images = [f for f in files if f.endswith("_cropped.jpg")]
    rng = random.Random(seed)
    return sorted(rng.sample(images, min(n, len(images))))


def download_sample(filenames):
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    local_paths = []
    for fname in filenames:
        dest = IMAGES_DIR / fname
        if not dest.exists():
            src = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=fname)
            dest.write_bytes(Path(src).read_bytes())
        local_paths.append(dest)
    return local_paths


def run_easyocr(image_paths):
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True)
    rows = []
    for i, path in enumerate(image_paths):
        result = reader.readtext(str(path), allowlist="ABCDEFGHIJKLMNOPRSTUVYZ0123456789")
        # coklu metin parcasini soldan saga sirala ve birlestir (ör. "34" + "ABC123")
        result.sort(key=lambda r: r[0][0][0])
        raw_text = "".join(text for _, text, _ in result).upper().replace(" ", "")
        mean_conf = sum(conf for _, _, conf in result) / len(result) if result else 0.0
        rows.append({"filename": path.name, "easyocr_raw": raw_text, "easyocr_conf": round(mean_conf, 4)})
        if (i + 1) % 20 == 0:
            print(f"  OCR: {i + 1}/{len(image_paths)}")
    return rows


def build_labels(rows):
    for row in rows:
        result = validate_and_correct(row["easyocr_raw"])
        auto_accept = (
            result["valid"]
            and row["easyocr_conf"] >= AUTO_ACCEPT_CONF
            and (result["n_corrections"] or 0) <= AUTO_ACCEPT_MAX_CORRECTIONS
        )
        row["format_valid"] = result["valid"]
        row["postprocess_plate"] = result["plate"] or ""
        row["ground_truth"] = result["plate"] if auto_accept else ""
        row["needs_review"] = not auto_accept
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=SAMPLE_N)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"{args.n} dosya secildi (seed={args.seed}), indiriliyor...")
    filenames = sample_filenames(args.n, args.seed)
    image_paths = download_sample(filenames)
    print(f"{len(image_paths)} goruntu indirildi: {IMAGES_DIR}")

    print("EasyOCR on-tahmini calistiriliyor...")
    rows = run_easyocr(image_paths)
    rows = build_labels(rows)

    df = pd.DataFrame(rows)
    out_path = RAW_DIR / "labels.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")

    n_auto = (~df["needs_review"]).sum()
    n_review = df["needs_review"].sum()
    print(f"\n{out_path} yazildi: {len(df)} satir.")
    print(f"  Otomatik kabul edilen (format-gecerli + guven>={AUTO_ACCEPT_CONF}): {n_auto}")
    print(f"  Elle/manuel inceleme gereken: {n_review}")


if __name__ == "__main__":
    main()
