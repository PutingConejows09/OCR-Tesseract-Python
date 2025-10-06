from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Test print
print("Cloudinary Cloud Name:", os.getenv("CLOUDINARY_CLOUD_NAME"))


import os, csv, re
import cv2
import numpy as np
import pytesseract
from rapidfuzz import process, fuzz
from unidecode import unidecode

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ---------------- CONFIG ----------------
IMAGES_DIR = "images"
OUTPUT_DIR = "output"
SKU_FILE = os.path.join("data", "sku_dict.csv")

TESS_CONFIG = r'--oem 1 --psm 6 -l eng'

IGNORE_WORDS = [
    "TOTAL", "AMOUNT", "VAT", "PAYMENT", "CHANGE",
    "CASH", "DEBIT", "CREDIT", "CARD", "SUKI", "ITEM", "TENDERED"
]

PRICE_REGEX = re.compile(r'([A-Z0-9#\-\s]+?)\s+(\d{1,4}(?:\.\d{2})?)$')

# ---------------- HELPERS ----------------
def normalize_text(text):
    text = unidecode(text).upper()
    text = re.sub(r'[^A-Z0-9#\s./-]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def load_sku_dict():
    skus = []
    if not os.path.exists(SKU_FILE):
        print("⚠️ SKU dictionary not found!")
        return skus
    with open(SKU_FILE, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            skus.append({
                "id": row["sku_id"].strip(),
                "brand": row["brand"].strip(),
                "name": row["name"].strip(),
                "aliases": [normalize_text(a) for a in row["aliases"].split(";")]
            })
    return skus

def match_sku(name, skus, threshold=80):
    norm = normalize_text(name)
    best_match = None
    best_score = 0
    for sku in skus:
        for alias in sku["aliases"]:
            score = fuzz.token_set_ratio(norm, alias)
            if score > best_score:
                best_score = score
                best_match = sku
    if best_match and best_score >= threshold:
        return best_match["id"], best_match["name"], best_score
    else:
        return "", "", best_score

def preprocess_image(path):
    img = cv2.imread(path)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize image (make text larger for Tesseract)
    scale = 2.0
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoise slightly and sharpen
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    sharpen = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    # Adaptive threshold to binarize
    th = cv2.adaptiveThreshold(sharpen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 10)

    # Invert so text is black on white (Tesseract prefers this)
    inv = 255 - th

    # Morphological opening to clean small dots
    kernel = np.ones((1,1), np.uint8)
    clean = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)

    return clean

def is_ignored(line):
    """Skip lines that contain totals or non-product information."""
    for word in IGNORE_WORDS:
        if word in line:
            return True
    return False

# ---------------- MAIN ----------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    skus = load_sku_dict()
    images = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if not images:
        print("⚠️ No images found in the images folder.")
        return

    output_file = os.path.join(OUTPUT_DIR, "ocr_results.csv")
    with open(output_file, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Detected Item", "Price", "Matched SKU ID", "Matched Name", "Match Score"])

        for img_name in images:
            path = os.path.join(IMAGES_DIR, img_name)
            print(f"🔍 Processing: {img_name}")
            img = preprocess_image(path)
            text = pytesseract.image_to_string(img, config=TESS_CONFIG)
            lines = text.split("\n")

            for line in lines:
                line = normalize_text(line)
                if not line or is_ignored(line):
                    continue

                m = PRICE_REGEX.match(line)
                if m:
                    item_name = m.group(1).strip()
                    price = m.group(2).strip()
                    sku_id, matched_name, score = match_sku(item_name, skus)
                    writer.writerow([img_name, item_name, price, sku_id, matched_name, score])

    print(f"\n✅ Done! Results saved in: {output_file}")

if __name__ == "__main__":
    main()
