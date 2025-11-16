"""
Example usage of the DICOM PHI Anonymizer
"""

from phi_anonymizer import DICOMPHIAnonymizer
import logging

# Setup logging to see progress
logging.basicConfig(level=logging.INFO)

# Example 1: Process a single DICOM file
def example_single_file():
    """Example of processing a single DICOM file."""
    anonymizer = DICOMPHIAnonymizer()
    anonymizer.process_dicom('input_dicoms/sample.dcm', 'output_dicoms/sample_anonymized.dcm')

# Example 2: Process entire folder
def example_folder():
    """Example of processing an entire folder."""
    anonymizer = DICOMPHIAnonymizer()
    anonymizer.process_folder('input_dicoms', 'output_dicoms')

# Example 3: Custom configuration
def example_custom_config():
    """Example with custom settings."""
    anonymizer = DICOMPHIAnonymizer(
        confidence_threshold=0.6,  # Higher confidence threshold
        expansion_pixels=5,         # More expansion around text
        inpaint_method='ns',        # Use Navier-Stokes inpainting
        inpaint_radius=5            # Larger inpainting radius
    )
    anonymizer.process_folder('input_dicoms', 'output_dicoms')

if __name__ == "__main__":
    # Uncomment the example you want to run:
    # example_single_file()
    # example_folder()
    example_custom_config()

