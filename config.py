import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_images"
OUTPUT_DIR = BASE_DIR / "output_images"
MASK_DIR = BASE_DIR / "masks"
MODELS_DIR = BASE_DIR / "models"

# Detection settings
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 150
MIN_CONTOUR_AREA = 100
MAX_CONTOUR_AREA = 50000

# Inpainting settings
INPAINT_DEFAULT_PAD = 10

# Create directories if they don't exist
for d in [INPUT_DIR, OUTPUT_DIR, MASK_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
