"""Faz 3: EasyOCR wrapper - kirpilmis plaka goruntusunden ham metin okur.

PaddleOCR yerine EasyOCR kullanilıyor (bkz. proje plani): saf PyTorch oldugu
icin zaten kurulu torch+CUDA ortamina sorunsuz ekleniyor, Windows'ta
paddlepaddle-GPU kurulumunun yaygin sorunlarindan kaciniliyor. Turk plakalari
standart Latin harf+rakam kullandigi icin pretrained EasyOCR (fine-tune
gerekmeden) yeterli; asil katki `postprocess.py`'daki format dogrulama ve
karakter karisikligi duzeltme katmani.
"""
import easyocr

from postprocess import VALID_LETTERS

ALLOWLIST = VALID_LETTERS + "0123456789"


class PlateOCR:
    def __init__(self, gpu=True):
        self.reader = easyocr.Reader(["en"], gpu=gpu)

    def read(self, plate_image):
        """Kirpilmis plaka goruntusunu okur.

        Returns:
            (raw_text, mean_confidence) - hicbir metin bulunamazsa ("", 0.0)
        """
        if plate_image is None or plate_image.size == 0:
            return "", 0.0

        results = self.reader.readtext(plate_image, allowlist=ALLOWLIST)
        if not results:
            return "", 0.0

        # coklu metin parcasini soldan saga sirala (ör. iki satirli/bosluklu plakalarda)
        results.sort(key=lambda r: r[0][0][0])
        raw_text = "".join(text for _, text, _ in results).upper().replace(" ", "")
        mean_conf = sum(conf for _, _, conf in results) / len(results)
        return raw_text, mean_conf
