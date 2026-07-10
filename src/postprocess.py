"""Faz 3: Turkce plaka format dogrulama + karakter karisikligi duzeltme.

Turk plakalari `il_kodu(2 rakam) + harf_blok(1-3 harf) + rakam_blok(2-5 rakam)`
formatindadir. Karayollari Trafik Yonetmeligi'ne gore gecerli harf/rakam blok
kombinasyonlari (toplam 7 veya 8 karakter):
  1 harf + 4 rakam   (ör. 34 A 1234)
  1 harf + 5 rakam   (ör. 34 A 12345)
  2 harf + 3 rakam   (ör. 34 AB 123)
  2 harf + 4 rakam   (ör. 34 AB 1234)
  3 harf + 2 rakam   (ör. 34 ABC 12)
  3 harf + 3 rakam   (ör. 34 ABC 123)
Ilk versiyonda sadece (1,4)/(2,3)/(3,2) destekleniyordu (hepsi 7 karakter
varsayimiyla); data/raw/ocr_eval orneklemindeki gercek goruntuler ("66 AAK 718",
"66 ABC 277" gibi 3 harf + 3 rakamli plakalar) elle kontrol edilince bu
varsayimin eksik oldugu ortaya cikti, 8 karakterlik (2,4)/(3,3)/(1,5)
kombinasyonlari da eklendi. Harf setinde Q, W, X kullanilmaz (Turk
alfabesinde yok) ve il kodu 01-81 araligindadir.

OCR motorlari rakam/harf gorsel olarak benzer karakterleri sik karistirir
(0/O, 1/I, 5/S, 8/B, 2/Z, 6/G). Bu modul, ham OCR ciktisi gecerli formata
uymuyorsa, sadece "beklenen konumdaki karakter turu" (rakam/harf) ile
uyusmayan karakterleri karsilik gelen ikiziyle degistirerek gecerli bir
format arar - korlemesine global replace yapmaz.

Ayrica gercek ornekler incelenince iki OCR gurultusu daha tespit edildi:
  - Soldaki mavi "TR" euroband seridi metnin basina eklenebiliyor.
  - "TR" ile plaka arasindaki ayirici cizgi bazen fazladan bir "I" harfi
    olarak okunuyor (ör. "TRI66KK677" -> gercek plaka "66 KK 677").
Bu iki durum da onekleri farkli varyantlar halinde deneyip en az duzeltme
gerektiren gecerli sonucu secerek ele alinir.
"""
import re

VALID_LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"  # Turk alfabesinde Q, W, X yok
IL_KODU_MIN, IL_KODU_MAX = 1, 81

# (harf sayisi, rakam sayisi) - gecerli 6 kombinasyon, toplam uzunluk (2 + harf + rakam) 7 ya da 8
FORMATS = [(1, 4), (1, 5), (2, 3), (2, 4), (3, 2), (3, 3)]
VALID_TOTAL_LENGTHS = {2 + n_letters + n_digits for n_letters, n_digits in FORMATS}  # {7, 8}

_FORMAT_ALTS = "|".join(
    rf"[{VALID_LETTERS}]{{{n_letters}}}\d{{{n_digits}}}" for n_letters, n_digits in FORMATS
)
TR_PLATE_RE = re.compile(rf"^(0[1-9]|[1-7]\d|8[01])({_FORMAT_ALTS})$")
"""Hizli, duzeltmesiz format kontrolu icin - `validate_and_correct` bunu kullanmaz."""

# OCR'in gorsel benzerlikten dolayi sik karistirdigi ciftler.
DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}
LETTER_TO_DIGIT = {v: k for k, v in DIGIT_TO_LETTER.items()}


def normalize(raw_text):
    """Buyuk harfe cevirir, bosluk/tire gibi ayiraclari temizler."""
    return re.sub(r"[\s\-.]", "", raw_text.upper())


def _prefix_variants(text):
    """Olasi "TR" euroband + ayirici cizgi gurultusunu farkli varyantlar olarak dener."""
    variants = [text]
    if text.startswith("TR") and len(text) > 2:
        stripped = text[2:]
        variants.append(stripped)
        if stripped and not stripped[0].isdigit():
            variants.append(stripped[1:])  # TR ile plaka arasindaki ayirici cizgi -> sahte "I"
    return variants


def _coerce(ch, want_digit):
    """ch'yi istenen turde (rakam/harf) dondurmeye calisir; olmuyorsa None."""
    if want_digit:
        if ch.isdigit():
            return ch
        return LETTER_TO_DIGIT.get(ch)
    else:
        if ch.isalpha() and ch in VALID_LETTERS:
            return ch
        return DIGIT_TO_LETTER.get(ch)


def _try_format(text, n_letters, n_digits):
    """text'i belirli bir il_kodu+harf+rakam sablonuna zorlar (uzunluk zaten eslesmis olmali)."""
    il_kodu_raw = text[0:2]
    letters_raw = text[2:2 + n_letters]
    digits_raw = text[2 + n_letters:]

    il_kodu_chars = [_coerce(c, want_digit=True) for c in il_kodu_raw]
    letter_chars = [_coerce(c, want_digit=False) for c in letters_raw]
    digit_chars = [_coerce(c, want_digit=True) for c in digits_raw]

    if None in il_kodu_chars or None in letter_chars or None in digit_chars:
        return None

    il_kodu = int("".join(il_kodu_chars))
    if not (IL_KODU_MIN <= il_kodu <= IL_KODU_MAX):
        return None

    candidate = "".join(il_kodu_chars) + "".join(letter_chars) + "".join(digit_chars)
    n_corrections = sum(1 for a, b in zip(text, candidate) if a != b)
    return candidate, n_corrections


def _best_match(text):
    """Verilen (onek gurultusu temizlenmis) metin icin, uzunluguna uyan tum formatlari dener."""
    best = None
    for n_letters, n_digits in FORMATS:
        if 2 + n_letters + n_digits != len(text):
            continue
        result = _try_format(text, n_letters, n_digits)
        if result is not None and (best is None or result[1] < best[1]):
            best = result
    return best


def validate_and_correct(raw_text):
    """Ham OCR metnini dogrular/duzeltir.

    "TR" oneki ve olasi ayirici-cizgi gurultusu icin birden fazla varyant
    denenir; tum varyantlar arasindan en az karakter duzeltmesi gerektiren
    gecerli sonuc secilir.

    Returns:
        dict(plate, valid, corrected, n_corrections) - `plate` gecerli formata
        uymuyorsa ve duzeltilemiyorsa None olur.
    """
    text = normalize(raw_text)

    best = None
    for variant in _prefix_variants(text):
        result = _best_match(variant)
        if result is not None and (best is None or result[1] < best[1]):
            best = result

    if best is None:
        return {"plate": None, "valid": False, "corrected": False, "n_corrections": None}

    plate, n_corrections = best
    return {"plate": plate, "valid": True, "corrected": n_corrections > 0, "n_corrections": n_corrections}


if __name__ == "__main__":
    examples = [
        "34ABC12",     # gecerli (3 harf + 2 rakam), duzeltme gerekmiyor
        "34 AB 123",   # gecerli (2 harf + 3 rakam), sadece bosluk temizligi
        "34ab123",     # gecerli, sadece kucuk harf normalize
        "TR66AAK718",  # gecerli (3 harf + 3 rakam), "TR" oneki atilir
        "TRI66KK677",  # gecerli (2 harf + 3 rakam), "TR" + ayirici-cizgi "I" gurultusu atilir
        "3481234",     # OCR 'B' harfini '8' rakami sanmis -> "34B1234" olarak duzeltilir
        "9934567",     # il kodu araligi disi (99) -> duzeltilemez
    ]
    for ex in examples:
        print(ex, "->", validate_and_correct(ex))
