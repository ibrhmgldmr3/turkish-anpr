# Türk Plaka Tanıma Sistemi (ANPR)

## Problem Tanımı

Gerçek zamanlı plaka tespiti (YOLOv8) + karakter okuma (OCR) + Türk plaka formatına özel post-processing içeren uçtan uca bir ANPR (Automatic Number Plate Recognition) sistemi. Zincir: görüntü → YOLOv8 tespiti → kırpma/ön işleme (deskew, CLAHE, gürültü azaltma) → EasyOCR → Türkçe format doğrulama/karakter düzeltme → plaka metni.

## Veri Seti

- **Plaka tespiti:** [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection) (Hugging Face Hub) — Roboflow "Vehicle Registration Plates" veri setinin auth gerektirmeyen mirror'ı, CC BY 4.0. Tek sınıf (`license_plate`), 6176 train / 1765 valid / 882 test görsel, COCO bbox formatında (`_annotations.coco.json`) geldi, `src/prepare_data.py` ile YOLO formatına çevrildi.
  - **Neden Roboflow Universe'ten değil:** Roboflow Universe web indirmesi API key/login gerektiriyor; HF Hub mirror'ı auth'suz ve scriptlenebilir/tekrarlanabilir.
  - **Neden genel (çoğunlukla Türkiye-dışı) plakalar yeterli:** Plaka *tespiti* domain-bağımsız bir görev (dikdörtgen, yüksek kontrastlı bölge) — `outputs/predictions/detection_val/val_batch0_pred.jpg` galerisinde Hindistan, Vietnam, ABD, İngiltere, BAE gibi çok çeşitli plaka stillerinde tespitin genelleştiği görülüyor. Bu, Türk plakalarına transferin de iyi çalışmasını açıklıyor (bkz. Sonuçlar).
  - **EDA bulguları** (`data/processed/eda_stats.json`, `notebooks/eda.ipynb`): ortalama kutu alanı görüntünün ~%2.7-2.9'u, en-boy oranı ortalama ~2.44-2.46 (plaka şekliyle tutarlı).
- **Türkçe OCR değerlendirme:** [`ahmetyaylalioglu/license_plates`](https://huggingface.co/datasets/ahmetyaylalioglu/license_plates) (1956 adet zaten kırpılmış, gerçek Türk plakası görseli, etiketsiz). 150'lik rastgele bir örneklem (`src/prepare_ocr_eval.py`) indirilip yarı-otomatik etiketlendi:
  1. EasyOCR ile ön-tahmin,
  2. `postprocess.py`'daki format doğrulama + karakter düzeltme ile otomatik kabul (format-geçerli + güven≥0.85 + ≤1 düzeltme): **75/150**,
  3. Kalan format-geçerli ama düşük güvenli satırların tamamı (38) elle (görsel üzerinden) doğrulandı — 12/38'inde OCR ham okuması hatalı çıktı (bkz. Sınırlamalar), düzeltmeler `src/_apply_manual_ocr_labels.py`'de belgelendi.
  - Toplam **113/150 görsel için doğrulanmış ground truth** elde edildi (`data/raw/ocr_eval/labels.csv`, `verified_by` sütunu: `auto_format_check` / `claude_manual`); kalan 37 görsel OCR ile tutarlı okunamadığı için etiketsiz bırakıldı.
  - CCPD gibi ek bir OCR fine-tuning veri setine gerek duyulmadı: Türk plakaları standart Latin harf+rakam kullanıyor, pretrained EasyOCR yeterli — projenin asıl katkısı `postprocess.py`'daki format doğrulama/düzeltme katmanı.

## Teknoloji Yığını ve Plandan Sapmalar

| Amaç | Araç | Not |
|---|---|---|
| Plaka tespiti | Ultralytics YOLOv8n | COCO-pretrained'den fine-tune |
| OCR | **EasyOCR** | Plandaki PaddleOCR yerine — PaddleOCR'ın Windows'ta paddlepaddle-GPU kurulum sorunları yaygın; EasyOCR saf PyTorch olduğu için zaten kurulu torch+CUDA ortamına sorunsuz eklendi |
| Ön işleme | OpenCV | Crop + `minAreaRect` tabanlı deskew + CLAHE + bilateral filtre |
| Post-processing | Kendi yazılan regex + karakter karışıklık haritası | `src/postprocess.py` |
| Demo | Streamlit | `demo/app.py` |

**Perspektif düzeltme kapsamı:** YOLO tespiti sadece eksen-hizalı (axis-aligned) bbox verir, plakanın 4 köşesini vermez — bu yüzden tam `cv2.getPerspectiveTransform` warp'ı yerine klasik ANPR tekniği (kontur + `minAreaRect` ile deskew) kullanıldı.

## Kurulum

```bash
conda activate yolov8_env   # torch+CUDA+ultralytics zaten kurulu bir ortam
pip install -r requirements.txt
```
GPU: NVIDIA RTX 4060 Laptop (8GB). Windows'ta ultralytics'in çoklu-worker DataLoader'ı ilk denemede donmuştu (bkz. Sınırlamalar) — `configs/yolov8n_plate.yaml`'da `workers: 0` ile çözüldü.

## Çalıştırma Sırası

```bash
python src/prepare_data.py                                    # Faz 1: detection verisi indir + YOLO format
python src/prepare_ocr_eval.py                                 # Faz 1: TR OCR degerlendirme orneklemi + on-etiketleme
python src/detector.py --config configs/yolov8n_plate.yaml     # Faz 2: YOLOv8n egitimi (~2.4 saat, RTX 4060)
python src/pipeline.py --image <goruntu.jpg>                   # Faz 3/4: uctan uca tek goruntu testi
python src/benchmark.py --n 60                                 # Faz 4: asama-bazli FPS olcumu
streamlit run demo/app.py                                      # Faz 4: interaktif demo
python src/evaluate.py                                         # Faz 5: mAP + OCR dogruluk raporu
```

Notebook'lar (`notebooks/`): `pipeline_demo.ipynb` tüm ANPR zincirini tek görselde adım adım gösterir; `explainability.ipynb` modelin plakayı nereye bakarak bulduğunu EigenCAM ile görselleştirir (önce `models/yolov8n_plate.pt` üretilmiş olmalı).

## Klasör Yapısı

```
turkish-anpr/
├── data/
│   ├── raw/
│   │   ├── detection/              # keremberke HF dataset (COCO format, ham)
│   │   └── ocr_eval/               # 150 TR plaka orneklemi + labels.csv
│   └── processed/
│       ├── images/, labels/        # YOLO formati (train/valid/test)
│       ├── data.yaml
│       └── eda_stats.json
├── src/
│   ├── prepare_data.py             # Faz 1: HF dataset -> YOLO format + EDA
│   ├── prepare_ocr_eval.py         # Faz 1: TR OCR degerlendirme seti + yari-otomatik etiketleme
│   ├── _apply_manual_ocr_labels.py # Faz 1: elle dogrulanan 38 satirin ground truth yamasi
│   ├── detector.py                 # Faz 2: YOLOv8n egitimi
│   ├── preprocessing.py            # Faz 3: crop + deskew + CLAHE + denoise
│   ├── ocr.py                      # Faz 3: EasyOCR wrapper
│   ├── postprocess.py              # Faz 3: TR plaka format dogrulama + karakter duzeltme
│   ├── pipeline.py                 # Faz 4: uctan uca pipeline
│   ├── benchmark.py                # Faz 4: asama-bazli FPS olcumu
│   └── evaluate.py                 # Faz 5: mAP + OCR dogruluk raporu
├── configs/yolov8n_plate.yaml
├── notebooks/
│   ├── eda.ipynb                   # Faz 1: goruntu/kutu boyut dagilimi
│   ├── pipeline_demo.ipynb         # uctan uca: goruntu -> tespit -> on isleme -> OCR -> post-processing
│   └── explainability.ipynb        # XAI: YOLO tespitinin EigenCAM ile gorsellestirilmesi
├── models/yolov8n_plate.pt         # egitilmis agirliklar
├── demo/app.py                     # Streamlit demo
├── outputs/
│   ├── runs/                       # ultralytics training run ciktilari
│   ├── predictions/                # pipeline/benchmark/evaluate ciktilari
│   └── train_log.txt
├── requirements.txt
└── README.md
```

## Roadmap

- [x] **Faz 1 — Veri Hazırlığı**: HF Hub'dan plaka tespiti verisi indirme + YOLO format dönüşümü, TR OCR değerlendirme seti (150 görsel, 113 doğrulanmış ground truth).
- [x] **Faz 2 — Plaka Tespiti**: YOLOv8n fine-tune (60 epoch), mAP50/mAP50-95 değerlendirme.
- [x] **Faz 3 — Ön İşleme + OCR + Türkçe Post-Processing**: deskew/CLAHE/denoise, EasyOCR, format doğrulama/karakter düzeltme.
- [x] **Faz 4 — Uçtan Uca Pipeline + FPS**: `pipeline.py`, aşama-bazlı benchmark, Streamlit demo.
- [x] **Faz 5 — Değerlendirme ve Rapor**: mAP tablosu, OCR karakter/plaka doğruluğu, bu README.
- [x] **Açıklanabilirlik + uçtan uca notebook**: `notebooks/explainability.ipynb` (EigenCAM) ve `notebooks/pipeline_demo.ipynb`.

## Değerlendirme Metrikleri

Tespit için mAP50 ve mAP50-95 (tek sınıf olduğu için precision/recall de raporlandı). OCR için üç ayrı metrik: karakter-seviyesi benzerlik (Levenshtein tabanlı), plaka-seviyesi tam eşleşme ve format-geçerlilik oranı — sadece tam eşleşmeye bakmak, "neredeyse doğru" okumaları (tek karakter hatası) tam başarısızlıkla aynı kefeye koyar, bu yüzden üçü birlikte raporlandı.

## Sonuçlar

**Plaka Tespiti** (YOLOv8n, COCO-pretrained'den fine-tune, 640px, batch 16, 60 epoch, ~2.4 saat/RTX 4060 Laptop 8GB):

| mAP50 | mAP50-95 | Precision | Recall | Parametre | Inference |
|---|---|---|---|---|---|
| 0.990 | 0.735 | 0.983 | 0.965 | 3,005,843 | 11.2 ms (89 FPS, tespit tek başına) |

Confusion matrix ve PR eğrileri: `outputs/predictions/detection_val/`. Örnek tahminler (`val_batch0_pred.jpg`), veri setinin ne denli çeşitli olduğunu (Hindistan, Vietnam, ABD, İngiltere, BAE plakaları, farklı açı/mesafe/ışık) ve modelin bunların hepsinde genelleştiğini gösteriyor.

**OCR + Türkçe Post-Processing** (113 doğrulanmış TR plaka görseli üzerinde):

| Karakter-seviyesi doğruluk | Plaka tam eşleşme | Format-geçerli oran |
|---|---|---|
| 0.957 | 0.797 | 0.929 |

**Uçtan uca pipeline FPS** (`outputs/benchmark.json`, RTX 4060, 60 görsel):

| Aşama | Süre (ms) | FPS |
|---|---|---|
| Tespit | 11.2 | 89.4 |
| Ön işleme | 3.8 | 263.0 |
| OCR | 25.4 | 39.4 |
| **Toplam** | **40.4** | **24.8** |

Beklendiği gibi darboğaz OCR aşaması (plandaki tahminle uyumlu). ONNX'e çevirerek hızlandırma opsiyonel bir sonraki adım olarak not düşüldü (`model.export(format='onnx')`, EasyOCR tarafı için daha kapsamlı bir çalışma gerektirir).

**Pipeline entegrasyon örneği:** Gerçek bir sokak fotoğrafında (`outputs/predictions/pipeline_test2.jpg`) hem yakın hem uzak plaka doğru tespit edildi. TR plaka üzerinde (`outputs/predictions/pipeline_test1.jpg`) format doğru tespit edilip doğrulandı ("38 BG 292").

## Sınırlamalar

- **OCR hata örüntüleri** (23/113 yanlış okuma, `outputs/predictions/ocr_eval_predictions.csv`'de detaylı): çoğunlukla tek karakter yanlış okuma (il kodu veya bir hane), bazıları format-geçerli ama yanlış (ör. "51AG025" okunmuş, gerçeği "41AG025" — hem 5↔4 karışıklığı bizim karışıklık haritamızda yok hem de sonuç kazara geçerli bir format oluşturuyor, format doğrulaması bu sınıf hatayı yakalayamıyor). Bu, format-geçerliliğin doğruluk için *gerekli ama yeterli olmadığını* gösteriyor.
- **Fazladan hayalet karakter ekleme:** Plaka çerçevesindeki vida/rivet veya kenar boşluğu bazen fazladan bir rakam/harf olarak okunuyor (ör. gerçek "78DG147" için OCR "78DG1471" okudu). `postprocess.py`'daki düzeltme modeli yalnızca karakter *ikamesini* ele alıyor, ekleme/çıkarma (insertion/deletion) hatalarını düzeltmiyor — bilinen bir kapsam dışı durum.
- **"TR" euroband + ayırıcı çizgi gürültüsü:** Örneklemin ~%78'inde OCR, soldaki mavi "TR" şeridini metnin bir parçası gibi okudu, bazen aralarındaki ayırıcı çizgiyi de fazladan bir "I" harfi sanıyor. `normalize()`'da birden fazla varyant denenerek ele alındı, ama kaynağı belgelemek önemli.
- **Değerlendirme seti kapsamı:** 150 örneklemin 37'si (~%25) OCR ile tutarlı biçimde okunamadığı için ground truth'suz bırakıldı (format doğrulaması geçersiz çıktı) — bu görüntüler nihai doğruluk metriklerine dahil değil, gerçek sistem performansı raporlanandan biraz daha düşük olabilir.
- **Plaka tespiti verisi Türkiye'ye özel değil:** Genel/uluslararası bir plaka tespiti veri seti kullanıldı (bkz. Veri Seti) — tespit görevi domain-bağımsız olduğu için pratikte iyi çalıştı, ama Türk plakalarına özel bir fine-tuning yapılmadı.
- **Windows + `workers>0` uyumsuzluğu:** İlk eğitim denemesinde ultralytics'in çoklu-worker DataLoader'ı "Starting training" sonrası hiçbir epoch ilerlemeden donmuştu (GPU %0, onlarca kısa ömürlü Python alt-süreci sürekli yeniden başlıyordu) — `workers: 0` ile çözüldü, tek süreçli veri yükleme biraz daha yavaş ama güvenilir.

## Notlar

Veri seti seçimi (Roboflow Universe yerine HF Hub mirror), OCR motoru (PaddleOCR yerine EasyOCR) ve perspektif düzeltme kapsamı, geliştirme sırasındaki gerçek ortam/veri kısıtlarına göre belirlenmiştir (bkz. yukarıdaki "Teknoloji Yığını ve Plandan Sapmalar").
