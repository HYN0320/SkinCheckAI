import requests
from PIL import Image
from io import BytesIO

def download_image(url: str) -> Image.Image:
    r = requests.get(url, timeout=20)
    r.raise_for_status()

    img = Image.open(BytesIO(r.content))

    # ✅ 모델 입력 안전하게 RGB 고정 (CMYK/RGBA/L 모두 방어)
    img = img.convert("RGB")
    return img
