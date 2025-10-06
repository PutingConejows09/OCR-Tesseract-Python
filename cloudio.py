# cloudio.py
# Handles Cloudinary uploads & downloads for OCR processing

import os
import requests
import cloudinary
import cloudinary.uploader
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Configure Cloudinary connection
cloudinary.config(
    cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
    api_key=os.getenv("CLOUDINARY_API_KEY"),
    api_secret=os.getenv("CLOUDINARY_API_SECRET"),
    secure=True
)

def upload_image(local_path: str) -> str:
    """
    Uploads a local image to Cloudinary and returns a normalized URL.
    """
    try:
        res = cloudinary.uploader.upload(
            local_path,
            folder="ngr/receipts",
            overwrite=True,
            resource_type="image"
        )
        # Build a URL optimized for OCR clarity
        url = cloudinary.CloudinaryImage(res["public_id"]).build_url(
            fetch_format="png",
            quality="auto",
            dpr="2.0"  # simulate ~300 DPI scaling
        )
        print(f"✅ Uploaded to Cloudinary: {url}")
        return url
    except Exception as e:
        print(f"❌ Upload failed for {local_path}: {e}")
        return ""

def download_bytes(url: str) -> bytes:
    """
    Downloads the image from Cloudinary and returns it as bytes (for OpenCV).
    """
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        print(f"✅ Downloaded from Cloudinary: {url}")
        return r.content
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return b""
