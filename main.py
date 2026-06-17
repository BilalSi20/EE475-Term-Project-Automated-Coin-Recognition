import cv2
import numpy as np
import csv
import os

# =============================
# PARAMETERS
# =============================
CENTER_RATIO = 0.20
DATASET_PATH = "coin_dataset.csv"
IMG_EXTS = (".jpg", ".jpeg", ".png")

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
        raise ValueError("No coin detected")
    cx, cy, r = np.uint16(np.around(circles[0][0]))
    return cx, cy, r

# =============================
# CENTER REGION EXTRACTION
# =============================
def extract_center_region(gray, cx, cy, r):
    center_r = int(r * CENTER_RATIO)
    mask = np.zeros_like(gray)
    cv2.circle(mask, (cx, cy), center_r, 255, -1)
    return cv2.bitwise_and(gray, mask)

# =============================
# BINARIZE
# =============================
def binarize(img):
    _, binary = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary

# =============================
# HU MOMENTS
# =============================
def compute_hu(binary):
    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()

    # log scale (standart)
    hu_log = []
    for h in hu:
        if h == 0:
            hu_log.append(0)
        else:
            hu_log.append(-np.sign(h) * np.log10(abs(h)))

    return hu_log

# =============================
# SAVE TO DATASET
# =============================
def save_to_dataset(country, hu):
    file_exists = os.path.isfile(DATASET_PATH)

    with open(DATASET_PATH, "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["country"] + [f"h{i}" for i in range(1, 8)])

        writer.writerow([country] + hu)

# =============================
# MAIN PIPELINE
# =============================
def process_image(image_path, country):
    img = load_image(image_path)
    gray, _ = preprocess(img)
    cx, cy, r = detect_coin(gray)
    center = extract_center_region(gray, cx, cy, r)
    binary = binarize(center)
    hu = compute_hu(binary)
    save_to_dataset(country, hu)

    print(f"[OK] {country} added to dataset")

# =============================
# EXAMPLE USAGE
# =============================
#process_image("turkey-1-new-kurus-2005.jpg", "Turkey")

def infer_country_from_filename(filename: str) -> str:
    # "turkey-1-lira-201.jpg" -> "Turkey"
    base = os.path.basename(filename)
    country_raw = base.split("-")[0].strip()
    return country_raw.capitalize()

def add_all_images_in_folder_to_dataset(folder_path: str):
    for name in sorted(os.listdir(folder_path)):
        if not name.lower().endswith(IMG_EXTS):
            continue

        img_path = os.path.join(folder_path, name)
        country = infer_country_from_filename(name)

        try:
            process_image(img_path, country)  # senin mevcut pipeline
        except Exception as e:
            print(f"[SKIPPED] {name} -> {e}")
        
add_all_images_in_folder_to_dataset("deney")

