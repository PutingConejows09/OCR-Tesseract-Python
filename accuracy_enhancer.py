# accuracy_enhancer.py
# Cleans, corrects, and evaluates OCR output quality

import re
from textblob import TextBlob
from spellchecker import SpellChecker
from rapidfuzz import fuzz
import pandas as pd

# ------------------------------------------------------
# 1️⃣ Text Cleaning & Normalization
# ------------------------------------------------------
def clean_text(text: str) -> str:
    """Remove non-printable chars and normalize spacing."""
    text = re.sub(r'[^A-Za-z0-9\s.,:%/-]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ------------------------------------------------------
# 2️⃣ Spell Correction
# ------------------------------------------------------
spell = SpellChecker(distance=1)
def correct_spelling(text: str) -> str:
    """Auto-correct obvious OCR word errors."""
    words = text.split()
    corrected = []
    for word in words:
        if len(word) > 2 and not word.isdigit():
            corrected.append(spell.correction(word) or word)
        else:
            corrected.append(word)
    return " ".join(corrected)

# ------------------------------------------------------
# 3️⃣ Fuzzy SKU Matching (optional)
# ------------------------------------------------------
def fuzzy_match_sku(ocr_word, sku_list):
    """Find closest SKU match to OCR word."""
    best_match = max(sku_list, key=lambda s: fuzz.token_sort_ratio(ocr_word, s))
    score = fuzz.token_sort_ratio(ocr_word, best_match)
    return best_match, score

# ------------------------------------------------------
# 4️⃣ Quality Evaluation
# ------------------------------------------------------
def evaluate_accuracy(ocr_text, ground_truth):
    """Compare OCR text vs reference and return score (0-100)."""
    return fuzz.ratio(ocr_text, ground_truth)

# ------------------------------------------------------
# 5️⃣ Enhancement Pipeline
# ------------------------------------------------------
def enhance_ocr_output(ocr_text, sku_list=None):
    """
    Full cleanup pipeline: clean → correct → match SKUs (optional).
    Returns dict with all intermediate stages.
    """
    cleaned = clean_text(ocr_text)
    corrected = correct_spelling(cleaned)

    sku_match = None
    if sku_list:
        sku_match = [fuzzy_match_sku(w, sku_list) for w in corrected.split()]

    return {
        "cleaned": cleaned,
        "corrected": corrected,
        "sku_match": sku_match
    }

# ------------------------------------------------------
# 6️⃣ Quick Self-Test
# ------------------------------------------------------
if __name__ == "__main__":
    raw_ocr = "N1DO Jr 9OOG BE4R BRND M1LO 9OOg"
    ground_truth = "NIDO Jr 900G BEAR BRAND MILO 900G"
    sku_list = ["NIDO JR 900G", "BEAR BRAND", "MILO 900G"]

    enhanced = enhance_ocr_output(raw_ocr, sku_list)
    score = evaluate_accuracy(enhanced["corrected"], ground_truth)

    print("\n🧾 Raw OCR:", raw_ocr)
    print("✨ Cleaned:", enhanced["cleaned"])
    print("🔠 Corrected:", enhanced["corrected"])
    print(f"📊 Similarity Score vs Ground Truth: {score:.2f}%")
