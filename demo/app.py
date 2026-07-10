"""Faz 4: Streamlit demo - goruntu yukle, plaka kutulari + okunan metni gor.

Kullanim:
    streamlit run demo/app.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline import ANPRPipeline  # noqa: E402

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "models" / "yolov8n_plate.pt"


@st.cache_resource
def get_pipeline():
    return ANPRPipeline(str(WEIGHTS_PATH))


def main():
    st.set_page_config(page_title="Turkce Plaka Tanima (ANPR)", layout="wide")
    st.title("Turkce Plaka Tanima Sistemi")
    st.caption("YOLOv8 (tespit) + EasyOCR (karakter okuma) + Turkce format dogrulama/duzeltme")

    if not WEIGHTS_PATH.exists():
        st.error(f"Egitilmis agirlik bulunamadi: {WEIGHTS_PATH}. Once `python src/detector.py --config configs/yolov8n_plate.yaml` calistirin.")
        return

    uploaded = st.file_uploader("Bir goruntu yukleyin", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Devam etmek icin bir arac/plaka goruntusu yukleyin.")
        return

    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    pipeline = get_pipeline()
    with st.spinner("Tespit + OCR calisiyor..."):
        annotated, plates = pipeline.run_and_draw(image)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Girdi")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Tespit + Okuma")
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.subheader(f"Bulunan plakalar ({len(plates)})")
    if not plates:
        st.warning("Hicbir plaka tespit edilemedi.")
    for i, p in enumerate(plates, 1):
        status = "gecerli" if p.valid else "gecersiz/dusuk guven"
        corrected_note = " (duzeltildi)" if p.corrected else ""
        st.write(
            f"**{i}.** Tespit guveni: {p.det_conf:.2f} | OCR guveni: {p.ocr_conf:.2f} | "
            f"Ham metin: `{p.raw_text}` -> Plaka: **{p.plate or '-'}** ({status}{corrected_note})"
        )


if __name__ == "__main__":
    main()
