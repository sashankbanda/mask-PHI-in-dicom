"""
Inpainting functionality to fill masked regions naturally
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Inpainter:
    """Handles inpainting of masked regions in images."""
    
    def __init__(self, method: str = 'telea', radius: int = 3, iterations: int = 1):
        """
        Initialize inpainter.
        
        Args:
            method: Inpainting method ('telea' or 'ns')
            radius: Inpainting radius
            iterations: Number of inpainting passes
        """
        self.method = method
        self.radius = radius
        self.iterations = iterations
        
        if method == 'telea':
            self.inpaint_method = cv2.INPAINT_TELEA
        elif method == 'ns':
            self.inpaint_method = cv2.INPAINT_NS
        else:
            raise ValueError(f"Unknown inpainting method: {method}")
    
    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Inpaint masked regions in the image.
        
        Args:
            image: Input image (uint8, grayscale or RGB)
            mask: Binary mask (uint8, 0 or 255) indicating regions to inpaint
            
        Returns:
            Inpainted image
        """
        # Ensure mask is binary
        if mask.max() > 1:
            mask_binary = (mask > 127).astype(np.uint8) * 255
        else:
            mask_binary = (mask * 255).astype(np.uint8)
        
        # Perform inpainting with multiple iterations if specified
        inpainted = image.copy()
        original_mask = mask_binary.copy()
        
        # Use smaller radius for precise masks to minimize interference with scan data
        effective_radius = self.radius
        
        for iteration in range(self.iterations):
            if len(inpainted.shape) == 2:
                # Grayscale
                inpainted = cv2.inpaint(inpainted, mask_binary, effective_radius, self.inpaint_method)
            else:
                # Color image - inpaint each channel separately
                channels = []
                for i in range(inpainted.shape[2]):
                    channel_inpainted = cv2.inpaint(
                        inpainted[:, :, i], 
                        mask_binary, 
                        effective_radius, 
                        self.inpaint_method
                    )
                    channels.append(channel_inpainted)
                inpainted = np.stack(channels, axis=2)
            
            # For subsequent iterations, keep same mask and radius
            # Don't expand mask to avoid affecting more scan data
            if iteration < self.iterations - 1:
                mask_binary = original_mask.copy()
        
        logger.debug(f"Inpainted {np.sum(original_mask > 0)} pixels using {self.method} method ({self.iterations} iterations)")
        return inpainted

