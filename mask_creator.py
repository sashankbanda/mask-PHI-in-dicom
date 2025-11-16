"""
Creates pixel-accurate masks for text regions
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class MaskCreator:
    """Creates masks for text regions to be inpainted."""
    
    def __init__(self, expansion_pixels: int = 3):
        """
        Initialize mask creator.
        
        Args:
            expansion_pixels: Pixels to expand mask around detected text
        """
        self.expansion_pixels = expansion_pixels
    
    def create_mask_from_bboxes(self, image_shape: Tuple[int, int], 
                                bboxes: List[List[Tuple[int, int]]]) -> np.ndarray:
        """
        Create a binary mask from bounding boxes.
        
        Args:
            image_shape: Shape of the image (height, width)
            bboxes: List of bounding boxes, each as 4 corner points
            
        Returns:
            Binary mask (uint8, 0 or 255)
        """
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        
        for bbox in bboxes:
            # Expand bbox
            xs = [point[0] for point in bbox]
            ys = [point[1] for point in bbox]
            
            x_min = max(0, int(min(xs) - self.expansion_pixels))
            x_max = min(image_shape[1], int(max(xs) + self.expansion_pixels))
            y_min = max(0, int(min(ys) - self.expansion_pixels))
            y_max = min(image_shape[0], int(max(ys) + self.expansion_pixels))
            
            # Fill rectangle in mask
            mask[y_min:y_max, x_min:x_max] = 255
        
        return mask
    
    def create_mask_from_detections(self, image_shape: Tuple[int, int], 
                                    detections: List[Dict]) -> np.ndarray:
        """
        Create mask from text detections.
        
        Args:
            image_shape: Shape of the image (height, width)
            detections: List of detection dictionaries with 'bbox' key
            
        Returns:
            Binary mask (uint8, 0 or 255)
        """
        bboxes = [det['bbox'] for det in detections]
        return self.create_mask_from_bboxes(image_shape, bboxes)
    
    def refine_mask(self, mask: np.ndarray, image: np.ndarray) -> np.ndarray:
        """
        Refine mask using morphological operations to ensure clean edges and better coverage.
        
        Args:
            mask: Binary mask
            image: Original image for reference
            
        Returns:
            Refined binary mask
        """
        # Apply morphological operations to clean up and expand the mask
        # Use a larger kernel for better coverage
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        
        # Close small gaps
        mask_refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        
        # Dilate slightly to ensure full coverage
        mask_refined = cv2.dilate(mask_refined, kernel_dilate, iterations=1)
        
        # Remove small noise
        mask_refined = cv2.morphologyEx(mask_refined, cv2.MORPH_OPEN, kernel_dilate)
        
        return mask_refined

