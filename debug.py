import cv2
import numpy as np
import os
import csv

# =============================
# PARAMETERS
# =============================
CENTER_RATIO = 0.70
DATASET_PATH = "coin_dataset.csv"
DEBUG_ROOT = "debug_outputs"

# =============================
# UTILS
# =============================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_debug(img, path):
    cv2.imwrite(path, img)

# =============================
# LOAD IMAGE
# =============================
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Image could not be loaded")
    return img

# =============================
# PREPROCESS
# =============================
def preprocess(img, dbg_dir):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    edges = cv2.Canny(blur, 50, 150)

    save_debug(gray,  os.path.join(dbg_dir, "01_gray.png"))
    save_debug(blur,  os.path.join(dbg_dir, "02_blur.png"))
    save_debug(edges, os.path.join(dbg_dir, "03_edges.png"))

    return gray, edges

# =============================
# HOUGH CIRCLE
# =============================
def detect_coin(gray, dbg_dir):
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
        raise ValueError("No coin detected")

    cx, cy, r = np.uint16(np.around(circles[0][0]))

    # Debug: circle overlay
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(vis, (cx, cy), r, (0, 255, 0), 2)
    cv2.circle(vis, (cx, cy), 3, (0, 0, 255), -1)
    save_debug(vis, os.path.join(dbg_dir, "04_hough_circle.png"))

    return cx, cy, r

# =============================
# CENTER REGION
# =============================
def extract_center_region(gray, cx, cy, r, dbg_dir):
    center_r = int(r * CENTER_RATIO)
    mask = np.zeros_like(gray)
    cv2.circle(mask, (cx, cy), center_r, 255, -1)

    center = cv2.bitwise_and(gray, mask)
    save_debug(center, os.path.join(dbg_dir, "05_center_region.png"))

    return center

# =============================
# BINARIZE (MASK-AWARE)
# =============================
def binarize_center_only(center_gray, dbg_dir):
    mask = (center_gray > 0).astype(np.uint8)
    vals = center_gray[mask == 1]

    if vals.size < 50:
        raise ValueError("Center region too small")

    t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    binary = np.zeros_like(center_gray, dtype=np.uint8)
    binary[(center_gray > t) & (mask == 1)] = 255

    # polarity check
    if (binary > 0).mean() < 0.02:
        binary = 255 - binary

    save_debug(binary, os.path.join(dbg_dir, "06_binary.png"))
    return binary

# =============================
# HU MOMENTS
# =============================
def compute_hu(binary):
    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()

    hu_log = []
    for h in hu:
        if h == 0:
            hu_log.append(0.0)
        else:
            hu_log.append(float(-np.sign(h) * np.log10(abs(h))))
    return hu_log

# =============================
# MAIN PIPELINE (DEBUG ENABLED)
# =============================
def process_image(image_path, country="DEBUG"):
    name = os.path.splitext(os.path.basename(image_path))[0]
    dbg_dir = os.path.join(DEBUG_ROOT, name)
    ensure_dir(dbg_dir)

    img = load_image(image_path)
    gray, _ = preprocess(img, dbg_dir)
    cx, cy, r = detect_coin(gray, dbg_dir)
    center = extract_center_region(gray, cx, cy, r, dbg_dir)
    binary = binarize_center_only(center, dbg_dir)
    hu = compute_hu(binary)

    print(f"[DEBUG OK] {image_path}")
    print("Hu moments:", hu)

    return hu

process_image("test.png")