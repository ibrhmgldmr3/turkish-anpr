"""Faz 1 (bir kerelik yardimci script): format-gecerli ama dusuk-guvenli
satirlarin elle (gorsel) kontrolunden gecen ground truth degerlerini
labels.csv'ye isler.

Not: Bu script tek seferlik bir veri yamasi olarak yazilmistir, projenin
kalici pipeline'inin bir parcasi degildir (bu yuzden diger src/ dosyalari
gibi tekrar calistirilabilir/genel bir arac olarak tasarlanmamistir).
"""
from pathlib import Path

import pandas as pd

LABELS_PATH = Path("data/raw/ocr_eval/labels.csv")

# filename -> gorsel olarak dogrulanmis gercek plaka metni.
# Kaynak: 38 "format_valid" satirin tamami elle (goruntu uzerinden) kontrol edildi.
# 12/38'inde OCR ham okumasi hatali cikti (bkz. README "Sinirlamalar" - il kodu
# rakam karisikligi, harf/rakam karisikligi, plaka cercevesindeki vida/yazidan
# kaynaklanan fazladan hayalet karakter).
VERIFIED = {
    "1355_cropped.jpg": "38HY975",
    "1230_cropped.jpg": "27BMV19",
    "1129_cropped.jpg": "41AG025",   # duzeltildi: OCR "51AG025" okumustu (il kodu 5<->4 karismis)
    "117_cropped.jpg": "38BG292",
    "1258_cropped.jpg": "38JT294",
    "1301_cropped.jpg": "16BG047",
    "1452_cropped.jpg": "38GZ894",
    "1493_cropped.jpg": "06AH6281",
    "1499_cropped.jpg": "06YA1714",
    "1513_cropped.jpg": "33AAT658",  # duzeltildi: OCR "T"yi "7" okumus, format kaymasina yol acmis
    "1674_cropped.jpg": "34ZKF08",
    "353_cropped.jpg": "06ENS01",
    "425_cropped.jpg": "66AAJ981",
    "438_cropped.jpg": "38ZH360",
    "488_cropped.jpg": "66AAV714",
    "4_cropped.jpg": "66AP857",
    "502_cropped.jpg": "38VN385",
    "560_cropped.jpg": "34CSU407",   # duzeltildi: ham okuma cok gurultuluydu
    "564_cropped.jpg": "07AEN571",
    "586_cropped.jpg": "34FJ1383",   # duzeltildi: il kodu ilk hanesi 3<->0 karismis
    "648_cropped.jpg": "66KR311",
    "657_cropped.jpg": "50SB336",    # duzeltildi: son hane 8<->6 karismis
    "802_cropped.jpg": "06SD800",
    "829_cropped.jpg": "06COB911",
    "1122_cropped.jpg": "05ED689",
    "1148_cropped.jpg": "78DG147",   # duzeltildi: fazladan hayalet son hane
    "1393_cropped.jpg": "34KG2027",
    "1403_cropped.jpg": "66LM356",   # duzeltildi: M harfi N okunmus
    "1412_cropped.jpg": "34ZH7830",
    "1534_cropped.jpg": "06AZ8344",  # duzeltildi: ham okuma cok gurultuluydu
    "1628_cropped.jpg": "31V8416",   # duzeltildi: il kodu + bir hane karismis
    "1700_cropped.jpg": "27FD396",   # duzeltildi: fazladan hayalet harf
    "1701_cropped.jpg": "25FN590",
    "267_cropped.jpg": "19UH574",    # duzeltildi: fazladan hayalet son hane
    "286_cropped.jpg": "60BG759",
    "326_cropped.jpg": "06ADG508",
    "817_cropped.jpg": "66LN987",    # duzeltildi: fazladan hayalet son hane
    "856_cropped.jpg": "06CHF763",
}


def main():
    df = pd.read_csv(LABELS_PATH)
    df["verified_by"] = "auto_format_check"
    df.loc[df["needs_review"], "verified_by"] = ""

    n_corrected = 0
    for filename, true_plate in VERIFIED.items():
        mask = df["filename"] == filename
        assert mask.sum() == 1, f"{filename} bulunamadi ya da tekrarli"
        prev = df.loc[mask, "postprocess_plate"].iloc[0]
        if prev != true_plate:
            n_corrected += 1
        df.loc[mask, "ground_truth"] = true_plate
        df.loc[mask, "needs_review"] = False
        df.loc[mask, "verified_by"] = "claude_manual"

    df.to_csv(LABELS_PATH, index=False, encoding="utf-8")

    n_auto = (df["verified_by"] == "auto_format_check").sum()
    n_manual = (df["verified_by"] == "claude_manual").sum()
    n_unlabeled = (df["ground_truth"].isna() | (df["ground_truth"] == "")).sum()
    print(f"Guncellendi: {LABELS_PATH}")
    print(f"  auto_format_check: {n_auto}")
    print(f"  claude_manual: {n_manual} ({n_corrected} tanesi OCR ham okumasindan farkli cikti)")
    print(f"  etiketsiz (needs_review, format tutarsiz): {n_unlabeled}")


if __name__ == "__main__":
    main()
