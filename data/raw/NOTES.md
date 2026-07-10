# Veri Setlerini İndirme

Bu klasördeki veriler manuel indirme gerektirmez — `src/prepare_data.py` ve
`src/prepare_ocr_eval.py` scriptleri Hugging Face Hub'dan otomatik indirir
(auth/API key gerekmez).

## 1. Plaka tespiti — `detection/`

```bash
python src/prepare_data.py
```

Kaynak: [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection)
(Roboflow "Vehicle Registration Plates" veri setinin HF mirror'ı, CC BY 4.0).
`data/raw/detection/{train,valid,test}/` altına COCO formatında (görüntüler +
`_annotations.coco.json`) iner; script bunu otomatik olarak `data/processed/`
altına YOLO formatında çevirir.

## 2. Türkçe OCR değerlendirme seti — `ocr_eval/`

```bash
python src/prepare_ocr_eval.py
python src/_apply_manual_ocr_labels.py   # elle dogrulanan 38 satirin ground truth yamasi
```

Kaynak: [`ahmetyaylalioglu/license_plates`](https://huggingface.co/datasets/ahmetyaylalioglu/license_plates)
(1956 kırpılmış, gerçek Türk plakası görseli). 150 görsellik rastgele bir
örneklem indirilip `labels.csv`'ye yarı-otomatik etiketlenir (bkz. proje
README'sindeki "Veri Seti" bölümü).
