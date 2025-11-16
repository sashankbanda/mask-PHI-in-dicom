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
        Also merges nearby boxes on the same line to ensure complete coverage.
        
        Args:
            image_shape: Shape of the image (height, width)
            bboxes: List of bounding boxes, each as 4 corner points
            
        Returns:
            Binary mask (uint8, 0 or 255)
        """
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        
        if not bboxes:
            return mask
        
        # Group boxes by line (y-coordinate) to merge horizontally aligned text
        line_groups = self._group_boxes_by_line(bboxes, tolerance=15)
        
        for group in line_groups:
            if len(group) == 1:
                # Single box - use it directly
                bbox = group[0]
                xs = [point[0] for point in bbox]
                ys = [point[1] for point in bbox]
                
                x_min = max(0, int(min(xs) - self.expansion_pixels))
                x_max = min(image_shape[1], int(max(xs) + self.expansion_pixels))
                y_min = max(0, int(min(ys) - self.expansion_pixels))
                y_max = min(image_shape[0], int(max(ys) + self.expansion_pixels))
                
                mask[y_min:y_max, x_min:x_max] = 255
            else:
                # Multiple boxes on same line - merge them
                all_xs = []
                all_ys = []
                for bbox in group:
                    all_xs.extend([p[0] for p in bbox])
                    all_ys.extend([p[1] for p in bbox])
                
                x_min = max(0, int(min(all_xs) - self.expansion_pixels))
                x_max = min(image_shape[1], int(max(all_xs) + self.expansion_pixels))
                y_min = max(0, int(min(all_ys) - self.expansion_pixels))
                y_max = min(image_shape[0], int(max(all_ys) + self.expansion_pixels))
                
                # Fill entire merged region
                mask[y_min:y_max, x_min:x_max] = 255
        
        return mask
    
    def _group_boxes_by_line(self, bboxes: List[List[Tuple[int, int]]], tolerance: int = 15) -> List[List[List[Tuple[int, int]]]]:
        """Group bounding boxes that are on the same line (similar y-coordinates)."""
        if not bboxes:
            return []
        
        groups = []
        used = set()
        
        for i, bbox in enumerate(bboxes):
            if i in used:
                continue
            
            # Get y-center of this box
            ys = [p[1] for p in bbox]
            y_center = (min(ys) + max(ys)) / 2
            
            # Start a new group
            group = [bbox]
            used.add(i)
            
            # Find all boxes on the same line
            for j, other_bbox in enumerate(bboxes):
                if j in used or j == i:
                    continue
                
                other_ys = [p[1] for p in other_bbox]
                other_y_center = (min(other_ys) + max(other_ys)) / 2
                
                if abs(y_center - other_y_center) <= tolerance:
                    group.append(other_bbox)
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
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
        # Use larger kernels for better coverage of partial text
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        
        # Close small gaps between text fragments
        mask_refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        
        # Dilate to ensure full coverage of partial text
        mask_refined = cv2.dilate(mask_refined, kernel_dilate, iterations=2)
        
        # Remove small isolated noise (but keep large regions)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask_refined = cv2.morphologyEx(mask_refined, cv2.MORPH_OPEN, kernel_open)
        
        return mask_refined

