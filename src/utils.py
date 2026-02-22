# src/utils.py

import os
import requests
from PIL import Image
from io import BytesIO
import re
import torch


def download_image(image_url, save_path, max_retries=3):
    """
    Downloads an image from a URL and saves it locally.
    Handles retries in case of connection issues.
    """
    if os.path.exists(save_path):
        return save_path  # Already downloaded

    for attempt in range(max_retries):
        try:
            response = requests.get(image_url, timeout=10)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content)).convert("RGB")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            img.save(save_path)
            return save_path
        except Exception as e:
            print(f"[Attempt {attempt + 1}] Failed to download {image_url}: {e}")
    print(f"Failed to download after {max_retries} attempts: {image_url}")
    return None


def clean_text(text):
    """
    Basic text cleaning for catalog_content
    - Lowercase
    - Remove special characters (keep alphanumeric and spaces)
    """
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def log_price_transform(price):
    """
    Log-transform price to reduce impact of outliers
    """
    return torch.log1p(torch.tensor(price, dtype=torch.float32))


def exp_price_transform(log_price):
    """
    Inverse of log transform to get original price
    """
    return torch.expm1(log_price).item()
