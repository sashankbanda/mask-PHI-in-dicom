"""
Utilities for reading and writing DICOM files
"""

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid
import logging

logger = logging.getLogger(__name__)


def read_dicom(file_path):
    """
    Read a DICOM file and return the dataset and pixel array.
    
    Args:
        file_path: Path to the DICOM file
        
    Returns:
        tuple: (dicom_dataset, pixel_array, was_inverted)
    """
    try:
        ds = pydicom.dcmread(file_path)
        
        # Get pixel array as-is (don't invert - preserve original pixel values)
        pixel_array = ds.pixel_array.copy()
        
        # Store original photometric interpretation
        original_photometric = None
        if hasattr(ds, 'PhotometricInterpretation'):
            original_photometric = ds.PhotometricInterpretation
        
        # Normalize to 0-255 range for processing
        # Store original range for proper restoration
        original_min = pixel_array.min()
        original_max = pixel_array.max()
        original_dtype = pixel_array.dtype
        
        if pixel_array.dtype != np.uint8:
            pixel_array = normalize_to_uint8(pixel_array)
        
        return ds, pixel_array, original_photometric, original_min, original_max, original_dtype
    
    except Exception as e:
        logger.error(f"Error reading DICOM {file_path}: {str(e)}")
        raise


def normalize_to_uint8(pixel_array):
    """
    Normalize pixel array to uint8 (0-255) range.
    
    Args:
        pixel_array: Input pixel array
        
    Returns:
        numpy.ndarray: Normalized uint8 array
    """
    if pixel_array.max() == pixel_array.min():
        return np.zeros_like(pixel_array, dtype=np.uint8)
    
    normalized = ((pixel_array - pixel_array.min()) / 
                  (pixel_array.max() - pixel_array.min()) * 255)
    return normalized.astype(np.uint8)


def denormalize_from_uint8(pixel_array_uint8, original_min, original_max, original_dtype):
    """
    Convert uint8 array back to original range and dtype.
    
    Args:
        pixel_array_uint8: uint8 pixel array
        original_min: Original minimum value
        original_max: Original maximum value
        original_dtype: Original data type
        
    Returns:
        numpy.ndarray: Denormalized array
    """
    if original_max == original_min:
        return np.zeros_like(pixel_array_uint8, dtype=original_dtype)
    
    denormalized = (pixel_array_uint8.astype(np.float64) / 255.0 * 
                   (original_max - original_min) + original_min)
    
    return denormalized.astype(original_dtype)


def save_dicom(ds, pixel_array, output_path, original_min=None, original_max=None, 
               original_dtype=None, original_photometric=None):
    """
    Save DICOM file with updated pixel data.
    
    Args:
        ds: DICOM dataset
        pixel_array: Processed pixel array (uint8)
        output_path: Path to save the DICOM file
        original_min: Original minimum pixel value
        original_max: Original maximum pixel value
        original_dtype: Original pixel data type
        original_photometric: Original photometric interpretation
    """
    try:
        # Convert back to original range if needed
        if original_min is not None and original_max is not None and original_dtype is not None:
            pixel_array = denormalize_from_uint8(pixel_array, original_min, original_max, original_dtype)
        else:
            # Assume uint8 if no original info provided
            pixel_array = pixel_array.astype(np.uint8)
        
        # Update pixel data
        ds.PixelData = pixel_array.tobytes()
        
        # Update necessary tags
        if len(pixel_array.shape) >= 2:
            ds.Rows, ds.Columns = pixel_array.shape[:2]
        
        # Update BitsAllocated, BitsStored, HighBit based on data type
        if pixel_array.dtype == np.uint8:
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7
        elif pixel_array.dtype == np.uint16:
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
        
        # Preserve original photometric interpretation
        if original_photometric is not None:
            ds.PhotometricInterpretation = original_photometric
        elif not hasattr(ds, 'PhotometricInterpretation'):
            # Default to MONOCHROME2 if not present
            ds.PhotometricInterpretation = 'MONOCHROME2'
        
        # Generate new SOP Instance UID to avoid conflicts
        if hasattr(ds, 'SOPInstanceUID'):
            ds.SOPInstanceUID = generate_uid()
        
        # Save the file
        ds.save_as(output_path, write_like_original=False)
        logger.info(f"Saved anonymized DICOM to {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving DICOM {output_path}: {str(e)}")
        raise

