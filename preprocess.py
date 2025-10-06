# preprocess.py
# OpenCV-based preprocessing pipeline for receipts

import cv2
import numpy as np

def resize_to_dpi(img, target_dpi=300):
    """Rescale image to roughly 300 DPI equivalent."""
    h, w = img.shape[:2]
    scale = 300 / 96  # assuming typical 96 DPI images
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

def remove_noise_and_enhance(img):
    """Grayscale, denoise, sharpen, and enhance contrast."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    sharpen = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    return sharpen

def remove_shadows(img):
    """Removes background shadows using morphological operations."""
    rgb_planes = cv2.split(img)
    result_planes = []
    for plane in rgb_planes:
        dilated_img = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        bg_img = cv2.medianBlur(dilated_img, 21)
        diff_img = 255 - cv2.absdiff(plane, bg_img)
        norm_img = cv2.normalize(diff_img, None, 0, 255, cv2.NORM_MINMAX)
        result_planes.append(norm_img)
    return cv2.merge(result_planes)


def binarize_and_invert(img):
    """Convert to binary black text on white background using Otsu."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - th
    return inv



def deskew_image(img):
    """Automatically detect and correct tilt/skew angle safely."""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        gray = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(gray > 0))

        if coords.size == 0:
            # No text detected — skip deskewing
            return img

        rect = cv2.minAreaRect(coords)
        angle = rect[-1]

        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        return rotated

    except Exception as e:
        print(f"⚠️ Deskew skipped: {e}")
        return img


def crop_receipt_region(img):
    """Trim excess whitespace or black borders."""
    gray = cv2.threshold(img, 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(gray)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = img[y:y + h, x:x + w]
        return cropped
    return img

def preprocess_for_ocr(image_bytes):
    """Full pipeline: decode bytes → resize → deskew → clean → binarize → crop."""
    npimg = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    img = resize_to_dpi(img)
    img = deskew_image(img)
    img = remove_noise_and_enhance(img)
    img = binarize_and_invert(img)
    img = crop_receipt_region(img)
    return img


# Optional: Preview pipeline output for debugging
if __name__ == "__main__":
    import sys, os
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <image_path>")
        sys.exit(1)
    input_path = sys.argv[1]
    output_path = os.path.splitext(input_path)[0] + "_processed.png"

    img = cv2.imread(input_path)
    processed = remove_noise_and_enhance(img)
    cv2.imwrite(output_path, processed)

    print(f"✅ Processed image saved as: {output_path}")

def debug_pipeline(image_path):
    """Show each preprocessing step for visual comparison."""
    img = cv2.imread(image_path)
    steps = [
        ("Original", img),
        ("Resized", resize_to_dpi(img)),
    ]

    # Deskew
    deskewed = deskew_image(steps[-1][1])
    steps.append(("Deskewed", deskewed))

    # Noise + contrast
    enhanced = remove_noise_and_enhance(deskewed)
    steps.append(("Enhanced", enhanced))

    # Threshold
    binary = binarize_and_invert(enhanced)
    steps.append(("Binarized", binary))

    # Cropping
    cropped = crop_receipt_region(binary)
    steps.append(("Cropped", cropped))

    for title, frame in steps:
        cv2.imshow(title, frame)
        cv2.waitKey(0)

    cv2.destroyAllWindows()



# Test by running directly
if __name__ == "__main__":
    debug_pipeline("images/Alfamart.jpg")

