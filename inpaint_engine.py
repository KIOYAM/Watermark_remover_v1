import cv2
import torch
import numpy as np
import logging
from PIL import Image
from simple_lama_inpainting import SimpleLama

logger = logging.getLogger(__name__)

class InpaintEngine:
    def __init__(self):
        """
        Initializes the simple-lama inpainting model.
        Model is loaded automatically. We explicitly check if CUDA is truly
        available by allocating a tensor, falling back to CPU if it fails.
        """
        try:
            device_str = "cpu"
            if torch.cuda.is_available():
                try:
                    # Explicitly test if CUDA can allocate tensors 
                    # (helps avoid broken CUDA backend environments)
                    _ = torch.zeros(1).cuda()
                    device_str = "cuda"
                except Exception as e:
                    logger.warning(f"CUDA is reported as available, but test failed: {e}. Falling back to CPU mode.")
            
            logger.info(f"Loading SimpleLama using device: {device_str}")
            
            # Monkey-patch torch.jit.load to fix SimpleLama hardcoded CUDA loading bug
            _original_jit_load = torch.jit.load
            def _patched_jit_load(f, map_location=None, *args, **kwargs):
                if device_str == "cpu":
                    map_location = "cpu"
                return _original_jit_load(f, map_location=map_location, *args, **kwargs)
            
            torch.jit.load = _patched_jit_load
            
            try:
                device = torch.device(device_str)
                self.model = SimpleLama(device=device)
            except Exception as e:
                # One last fallback if even the try-catch above missed some weird initialization issue
                if device_str == "cuda":
                    logger.warning(f"Failed to initialize SimpleLama on GPU ({e}). Falling back to CPU...")
                    device_str = "cpu"
                    device = torch.device("cpu")
                    # Enforce map_location='cpu' for the fallback
                    def _patched_jit_load_fallback(f, map_location=None, *args, **kwargs):
                        return _original_jit_load(f, map_location="cpu", *args, **kwargs)
                    torch.jit.load = _patched_jit_load_fallback
                    self.model = SimpleLama(device=device)
                else:
                    raise e
            finally:
                # Restore original to avoid interfering with other PyTorch code
                torch.jit.load = _original_jit_load

            logger.info(f"Loaded SimpleLama Inpainting Model successfully on {device_str}.")
        except Exception as e:
            logger.error(f"Failed to load SimpleLama model: {e}")
            if 'torch.jit.load' in globals() and '_original_jit_load' in locals():
                torch.jit.load = _original_jit_load
            raise

    def process(self, image_np, mask_np):
        """
        Applies AI inpainting on the provided image and mask.
        Args:
            image_np: Original image in (H,W,3) RGB or BGR numpy array
            mask_np: Binary mask in (H,W) numpy array (255 for areas to inpaint)
        Returns:
            inpainted_np: Cleaned image as numpy array in same format as input
        """
        # SimpleLama expects PIL Images
        # Assuming input is BGR from OpenCV, convert to RGB for PIL
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image_np
            
        image_pil = Image.fromarray(image_rgb)
        
        # Mask needs to be PIL Image (L mode)
        mask_pil = Image.fromarray(mask_np).convert('L')
        
        try:
            # Inpaint using simple-lama
            result_pil = self.model(image_pil, mask_pil)
            
            # Convert back to numpy array (RGB)
            result_np = np.array(result_pil)
            
            # Convert back to BGR for OpenCV saving
            if len(image_np.shape) == 3 and image_np.shape[2] == 3:
                result_np = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
                
            return result_np
        except Exception as e:
            logger.error(f"Inpainting failed: {e}")
            raise
