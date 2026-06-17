# test.py
# Hu Moments + kNN country prediction (with safer dataset loading & batch-friendly behavior)

import os
import csv
import cv2
import numpy as np

# =============================
# PARAMETERS
# =============================
CENTER_RATIO = 0.20                 # try 0.30 / 0.40 / 0.50 in pilot
DATASET_PATH = "coin_dataset.csv"
IMG_EXTS = (".jpg", ".jpeg", ".png")

# =============================
# LOAD IMAGE
# =============================
def load_image(path: str):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Image could not be loaded: {path}")
    return img

# =============================
# PREPROCESS
# =============================
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    edges = cv2.Canny(blur, 50, 150)
    return gray, edges

# =============================
# HOUGH CIRCLE
# =============================
def detect_coin(gray):
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=gray.shape[0] // 2,
        param1=100,
        param2=30,
        minRadius=gray.shape[0] // 4,
        maxRadius=gray.shape[0] // 2
    )
    if circles is None:
        raise ValueError("No coin detected (HoughCircles returned None).")
    cx, cy, r = np.uint16(np.around(circles[0][0]))
    return int(cx), int(cy), int(r)

# =============================
# CENTER REGION EXTRACTION
# =============================
def extract_center_region(gray, cx, cy, r):
    center_r = max(1, int(r * CENTER_RATIO))
    mask = np.zeros_like(gray)
    cv2.circle(mask, (cx, cy), center_r, 255, -1)
    return cv2.bitwise_and(gray, mask)

# =============================
# BINARIZE
# =============================
def binarize(img):
    # Note: img contains background zeros (outside mask). Otsu still works in many cases.
    # If you see unstable results, we can threshold only inside the mask later.
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

# =============================
# HU MOMENTS
# =============================
def compute_hu(binary):
    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()

    # log scale (standard)
    hu_log = []
    for h in hu:
        if h == 0:
            hu_log.append(0.0)
        else:
            hu_log.append(float(-np.sign(h) * np.log10(abs(h))))
    return hu_log

# =============================
# DATASET IO
# =============================
def load_dataset(csv_path=DATASET_PATH):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    countries, feats = [], []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("Dataset CSV has no header.")
        required = ["country"] + [f"h{i}" for i in range(1, 8)]
        for col in required:
            if col not in reader.fieldnames:
                raise ValueError(f"Dataset missing column: {col}")

        for row in reader:
            countries.append(row["country"])
            feats.append([float(row[f"h{i}"]) for i in range(1, 8)])

    if len(feats) == 0:
        raise ValueError("Dataset is empty. Add samples first.")

    return np.array(feats, dtype=np.float32), np.array(countries)

# =============================
# FEATURE EXTRACTION (TEST IMAGE)
# =============================
def extract_hu_from_image(image_path: str):
    img = load_image(image_path)
    gray, _ = preprocess(img)
    cx, cy, r = detect_coin(gray)
    center = extract_center_region(gray, cx, cy, r)
    binary = binarize(center)
    hu = compute_hu(binary)
    return np.array(hu, dtype=np.float32)

def zscore_fit(X):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-9] = 1.0  # sıfıra yakınsa patlamasın
    return mu, sigma

def zscore_transform(X, mu, sigma):
    return (X - mu) / (sigma + 1e-9)


# =============================
# kNN PREDICTION
# =============================
def predict_country_knn(image_path: str, k: int = 3, dataset_csv=DATASET_PATH):
    if k < 1:
        raise ValueError("k must be >= 1")

    X, y = load_dataset(dataset_csv)
    q = extract_hu_from_image(image_path)

    # Euclidean distances
    mu, sigma = zscore_fit(X)
    Xz = zscore_transform(X, mu, sigma)
    qz = zscore_transform(q, mu, sigma)

    dists = np.linalg.norm(Xz - qz[None, :], axis=1)
    k = min(k, len(dists))
    idx = np.argsort(dists)[:k]

    nearest_labels = y[idx]
    nearest_dists = dists[idx]

    # majority vote
    values, counts = np.unique(nearest_labels, return_counts=True)
    pred = values[np.argmax(counts)]

    # more stable confidence from distance ratio (d1/d2)
    if len(nearest_dists) >= 2:
        d1, d2 = float(nearest_dists[0]), float(nearest_dists[1])
        ratio = d1 / (d2 + 1e-9)           
        conf = float(np.exp(-3.0 * ratio)) 
    else:
        conf = 1.0

    neighbors = list(zip(nearest_labels.tolist(), [float(x) for x in nearest_dists.tolist()]))
    return pred, conf, neighbors
