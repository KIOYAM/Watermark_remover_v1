import os
import argparse
import logging
import cv2
from pathlib import Path
from tqdm import tqdm

import config
from watermark_detector import WatermarkDetector
from mask_generator import MaskGenerator
from inpaint_engine import InpaintEngine

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

def is_image(filepath):
    """Check if file has an image extension."""
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    return filepath.suffix.lower() in valid_exts

def main():
    parser = argparse.ArgumentParser(description="Local Offline Watermark Removal System")
    parser.add_argument("--input", type=str, default=str(config.INPUT_DIR), help="Path to input images directory")
    parser.add_argument("--output", type=str, default=str(config.OUTPUT_DIR), help="Path to output images directory")
    parser.add_argument("--masks", type=str, default=str(config.MASK_DIR), help="Path to save masks (optional)")
    parser.add_argument("--manual-mask", action="store_true", help="Use manual mask drawing instead of automatic detection")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    masks_dir = Path(args.masks)

    # Ensure directories exist
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return

    # Gather images
    image_paths = [p for p in input_dir.rglob("*") if p.is_file() and is_image(p)]
    if not image_paths:
        logger.info(f"No images found in {input_dir}")
        return

    logger.info(f"Found {len(image_paths)} images to process.")

    # Initialize modules
    logger.info("Initializing models and modules...")
    try:
        engine = InpaintEngine()
    except Exception as e:
        logger.error(f"Failed to initialize Inpaint Engine: {e}")
        return

    detector = WatermarkDetector(
        canny_dir1=config.CANNY_THRESHOLD1,
        canny_dir2=config.CANNY_THRESHOLD2,
        min_area=config.MIN_CONTOUR_AREA,
        max_area=config.MAX_CONTOUR_AREA
    )
    mask_gen = MaskGenerator(padding=config.INPAINT_DEFAULT_PAD)

    logger.info("Starting batch processing...")
    
    # Process batch
    for img_path in tqdm(image_paths, desc="Removing Watermarks", unit="img"):
        try:
            # Read image preserving orientation/color
            image = cv2.imread(str(img_path))
            if image is None:
                logger.warning(f"Could not read image: {img_path}")
                continue

            # Generate mask
            if args.manual_mask:
                mask = mask_gen.manual_mask(image)
            else:
                bboxes = detector.detect_watermark(image)
                if not bboxes:
                    logger.warning(f"No watermark detected automatically for {img_path.name}. Skipping or please manually mask.")
                    continue
                mask = mask_gen.generate_mask(image, bboxes)

            # Save mask for debugging/checking
            mask_filename = masks_dir / f"{img_path.stem}_mask.png"
            cv2.imwrite(str(mask_filename), mask)

            # Inpaint
            clean_image = engine.process(image, mask)

            # Save Output (always default to PNG to preserve quality without unnecessary recompression if JPG)
            # Requirements state: "use PNG output by default"
            # Output filename: e.g. input_images/photo1.jpg -> output_images/photo1_clean.png
            out_filename = output_dir / f"{img_path.stem}_clean.png"
            cv2.imwrite(str(out_filename), clean_image)
            
        except Exception as e:
            logger.error(f"Error processing {img_path.name}: {e}")

    logger.info("Batch processing complete.")

if __name__ == "__main__":
    main()
