"""Faz 3: Tespit edilen plaka bolgesi icin kirpma + on isleme.

YOLO tespiti sadece eksen-hizali (axis-aligned) bbox verir, plakanin 4 kosesini
vermez - bu yuzden tam bir `cv2.getPerspectiveTransform` warp'i yerine klasik
ANPR yaklasimi kullanilir: kirpilmis bolgede en buyuk konturun `minAreaRect`'i
uzerinden egiklik acisi tahmin edilip goruntu dondurulerek duzeltilir (deskew).
Ardindan CLAHE ile kontrast artirma ve bilateral filtre ile gurultu azaltma
uygulanir (ozellikle gece/dusuk isik senaryolari icin).
"""
import cv2
import numpy as np


def crop_plate(image, bbox_xyxy, margin=0.15):
    """bbox (x1, y1, x2, y2) piksel koordinatlarinda; margin oraninda genisletilerek kirpar."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    x1 = max(0, int(x1 - mx))
    y1 = max(0, int(y1 - my))
    x2 = min(w, int(x2 + mx))
    y2 = min(h, int(y2 + my))
    return image[y1:y2, x1:x2]


def deskew(plate_crop, max_angle=20.0):
    """En buyuk kontur uzerinden egiklik acisini tahmin edip duzeltir."""
    if plate_crop.size == 0:
        return plate_crop

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate_crop

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.1 * plate_crop.shape[0] * plate_crop.shape[1]:
        return plate_crop

    rect = cv2.minAreaRect(largest)
    angle = rect[-1]
    # cv2.minAreaRect acisi [-90, 0) araliginda; 90 dereceye yakinsa dik kenar secilmis demektir
    if angle < -45:
        angle += 90

    if abs(angle) > max_angle:
        return plate_crop

    h, w = plate_crop.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(plate_crop, rot_mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def enhance_contrast(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(image):
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)


def preprocess_plate(image, bbox_xyxy, margin=0.15):
    """Uctan uca: kirp -> deskew -> kontrast -> gurultu azaltma."""
    crop = crop_plate(image, bbox_xyxy, margin=margin)
    if crop.size == 0:
        return crop
    crop = deskew(crop)
    crop = enhance_contrast(crop)
    crop = denoise(crop)
    return crop
