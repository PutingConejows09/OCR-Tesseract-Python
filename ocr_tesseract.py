# ocr_tesseract.py
# Primary OCR engine using Tesseract

import cv2
import pytesseract
import numpy as np
from preprocess import preprocess_for_ocr

# Set Tesseract executable path (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Recommended Tesseract settings for receipts
TESS_CONFIG = r'--oem 3 --psm 6 -l eng -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:/.-'



def run_tesseract(image_bytes):
    """
    Run Tesseract OCR on preprocessed image bytes.
    Returns extracted text.
    """
    try:
        # Preprocess the image first
        img = preprocess_for_ocr(image_bytes)

        # Run OCR
        text = pytesseract.image_to_string(img, config=TESS_CONFIG)

        # Clean up and normalize
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        result = "\n".join(lines)
        return result

    except Exception as e:
        print(f"❌ Tesseract OCR failed: {e}")
        return ""

# Optional test mode
if __name__ == "__main__":
    import os

    # Example local image path
    test_path = "images/Alfamart.jpg"

    if not os.path.exists(test_path):
        print("❌ Test image not found.")
    else:
        with open(test_path, "rb") as f:
            image_bytes = f.read()

        text = run_tesseract(image_bytes)

        print("\n🧾 OCR Output:")
        print("--------------------------------")
        print(text)
        print("--------------------------------")
