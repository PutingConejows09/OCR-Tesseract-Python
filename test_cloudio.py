from cloudio import upload_image
from dotenv import load_dotenv
load_dotenv()

# Test upload of one local image (change filename if needed)
url = upload_image("images/Alfamart.jpg")

print("\nCloudinary returned URL:", url)