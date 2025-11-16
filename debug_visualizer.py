"""
Debug visualization utilities for text detection and masking
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class DebugVisualizer:
    """Creates debug preview images showing detected text regions."""
    
    def __init__(self, output_folder: str = "output_previews"):
        """
        Initialize debug visualizer.
        
        Args:
            output_folder: Folder to save preview images
        """
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)
    
    def create_preview_images(self, 
                             original_image: np.ndarray,
                             detections: List[Dict],
                             mask: np.ndarray,
                             inpainted_image: np.ndarray,
                             filename_base: str):
        """
        Create three preview images: original, overlay, and masked.
        
        Args:
            original_image: Original input image
            detections: List of text detections with 'bbox' key
            mask: Binary mask of detected text regions
            inpainted_image: Final inpainted image
            filename_base: Base filename (without extension) for output files
        """
        try:
            # Ensure images are uint8
            if original_image.dtype != np.uint8:
                original_uint8 = (original_image * 255).astype(np.uint8) if original_image.max() <= 1 else original_image.astype(np.uint8)
            else:
                original_uint8 = original_image.copy()
            
            if inpainted_image.dtype != np.uint8:
                inpainted_uint8 = (inpainted_image * 255).astype(np.uint8) if inpainted_image.max() <= 1 else inpainted_image.astype(np.uint8)
            else:
                inpainted_uint8 = inpainted_image.copy()
            
            # Convert to RGB if grayscale for overlay
            if len(original_uint8.shape) == 2:
                original_rgb = cv2.cvtColor(original_uint8, cv2.COLOR_GRAY2RGB)
            else:
                original_rgb = original_uint8.copy()
            
            # 1. Save original image
            original_path = self.output_folder / f"{filename_base}_original.jpg"
            if len(original_uint8.shape) == 2:
                cv2.imwrite(str(original_path), original_uint8)
            else:
                cv2.imwrite(str(original_path), cv2.cvtColor(original_uint8, cv2.COLOR_RGB2BGR))
            logger.debug(f"Saved original preview: {original_path}")
            
            # 2. Create overlay image with blue highlighting
            overlay_image = original_rgb.copy()
            overlay_image = self._draw_text_regions(overlay_image, detections, mask)
            overlay_path = self.output_folder / f"{filename_base}_overlay.jpg"
            cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR))
            logger.debug(f"Saved overlay preview: {overlay_path}")
            
            # 3. Save masked/inpainted image
            masked_path = self.output_folder / f"{filename_base}_masked.jpg"
            if len(inpainted_uint8.shape) == 2:
                cv2.imwrite(str(masked_path), inpainted_uint8)
            else:
                cv2.imwrite(str(masked_path), cv2.cvtColor(inpainted_uint8, cv2.COLOR_RGB2BGR))
            logger.debug(f"Saved masked preview: {masked_path}")
            
            logger.info(f"Generated debug previews for {filename_base}")
            
        except Exception as e:
            logger.error(f"Error creating preview images: {str(e)}", exc_info=True)
    
    def _draw_text_regions(self, image: np.ndarray, detections: List[Dict], 
                          mask: np.ndarray) -> np.ndarray:
        """
        Draw blue highlighting on detected text regions.
        
        Args:
            image: RGB image to draw on
            detections: List of text detections
            mask: Binary mask of text regions
            
        Returns:
            Image with blue highlighting
        """
        overlay = image.copy()
        
        # Create blue overlay for mask regions (RGB format: blue is channel 2)
        blue_overlay = np.zeros_like(overlay)
        blue_overlay[:, :, 2] = 255  # Blue channel in RGB
        
        # Apply blue overlay where mask is active (with transparency)
        mask_binary = (mask > 127).astype(np.float32) / 255.0
        if len(mask_binary.shape) == 2:
            mask_binary = np.stack([mask_binary] * 3, axis=2)
        
        # Blend blue overlay with original (50% opacity)
        alpha = 0.5
        overlay = (overlay * (1 - alpha * mask_binary) + 
                  blue_overlay * (alpha * mask_binary)).astype(np.uint8)
        
        # Also draw bounding boxes in blue (RGB format)
        for det in detections:
            bbox = det['bbox']
            # Convert bbox to integer points
            points = np.array([[int(p[0]), int(p[1])] for p in bbox], dtype=np.int32)
            # Draw filled polygon with semi-transparent blue
            overlay_copy = overlay.copy()
            cv2.fillPoly(overlay_copy, [points], (0, 0, 255))  # Blue in RGB
            overlay = cv2.addWeighted(overlay, 0.7, overlay_copy, 0.3, 0)
            # Draw outline in yellow for visibility
            cv2.polylines(overlay, [points], True, (255, 255, 0), 2)  # Yellow outline in RGB
        
        # Final blend with original for better visibility
        overlay = cv2.addWeighted(image, 0.5, overlay, 0.5, 0)
        
        return overlay

