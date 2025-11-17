# DICOM PHI Anonymizer

A Python system that automatically detects and removes burnt-in PHI (Protected Health Information) text from DICOM medical images using OCR and inpainting techniques.

## Features

- **Automatic Text Detection**: Uses EasyOCR to detect all text in DICOM images, including faint or blended text
- **PHI Identification**: Matches detected text against a configurable list of PHI keywords (Name, Patient ID, DOB, MRN, etc.)
- **Smart Masking**: Creates pixel-accurate masks that only cover text regions, preserving the medical image
- **Natural Inpainting**: Uses advanced inpainting algorithms to fill masked regions seamlessly
- **Batch Processing**: Processes entire folders of DICOM files automatically
- **Multi-frame Support**: Handles multi-frame DICOM files

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. **Note**: EasyOCR will automatically download its model files on first use. This may take a few minutes.

## Usage

### Basic Usage

Process all DICOM files in a folder:

```bash
python phi_anonymizer.py input_dicoms output_dicoms
```

### Command Line Arguments

- `input_folder`: Path to folder containing input DICOM files (.dcm)
- `output_folder`: Path to folder for anonymized output DICOM files
- `--confidence`: OCR confidence threshold (default: 0.5)
- `--expansion`: Pixels to expand mask around text (default: 3)

### Example

```bash
python phi_anonymizer.py ./input_dicoms ./output_dicoms --confidence 0.6 --expansion 5
```

### Programmatic Usage

```python
from phi_anonymizer import DICOMPHIAnonymizer

# Initialize anonymizer
anonymizer = DICOMPHIAnonymizer()

# Process a single file
anonymizer.process_dicom('input.dcm', 'output.dcm')

# Process entire folder
anonymizer.process_folder('input_dicoms', 'output_dicoms')
```

## Configuration

Edit `config.py` to customize:

- **PHI_KEYWORDS**: List of keywords to detect (case-insensitive)
- **TEXT_CONFIDENCE_THRESHOLD**: Minimum OCR confidence (0.0-1.0)
- **TEXT_EXPANSION_PIXELS**: Pixels to expand mask around detected text
- **INPAINT_METHOD**: Inpainting algorithm ('telea' or 'ns')
- **INPAINT_RADIUS**: Inpainting radius
- **OCR_LANGUAGES**: Languages for OCR (default: ['en'])
- **OUTPUT_* FLAGS**: Enable/disable inpainted, solid mask, or blurred outputs (each saved in its own subfolder)
- **BLUR SETTINGS**: `BLUR_KERNEL_SIZE` (odd int) and `BLUR_SIGMA` (higher = stronger blur)

## How It Works

1. **Read DICOM**: Loads DICOM file and extracts pixel data
2. **Text Detection**: Uses EasyOCR to detect all text regions in the image
3. **PHI Matching**: Checks detected text against PHI keywords and patterns
4. **Mask Creation**: Creates pixel-accurate binary masks for PHI text regions
5. **Inpainting**: Fills masked regions using inpainting algorithms to preserve image quality
6. **Save DICOM**: Writes anonymized DICOM file with original metadata preserved

📚 **For detailed documentation, see the [docs/](docs/) folder:**
- **[How It Works](docs/HOW_IT_WORKS.md)** - Overview and high-level explanation
- **[Process Guide](docs/PROCESS.md)** - Step-by-step user flow
- **[Pipeline Details](docs/PIPELINE.md)** - What happens behind the scenes
- **[Architecture](docs/ARCHITECTURE.md)** - Technical deep dive for engineers
- **[Planning](docs/PLANNING.md)** - Roadmap and future improvements

## File Structure

```
.
├── phi_anonymizer.py    # Main orchestrator script
├── dicom_utils.py       # DICOM reading/writing utilities
├── text_detector.py     # OCR and PHI detection
├── mask_creator.py      # Mask generation for text regions
├── inpainter.py         # Inpainting functionality
├── config.py            # Configuration settings
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Requirements

- Python 3.8+
- pydicom >= 2.4.0
- opencv-python >= 4.8.0
- easyocr >= 1.7.0
- numpy >= 1.24.0
- Pillow >= 10.0.0
- scikit-image >= 0.21.0

## Notes

- First run will download EasyOCR models (~100MB)
- Processing time depends on image size and number of text regions
- Multi-frame DICOMs are processed frame-by-frame
- Original DICOM metadata is preserved (except pixel data)
- The system creates a new SOP Instance UID for each anonymized file

## Troubleshooting

**Issue**: EasyOCR fails to initialize
- **Solution**: Ensure internet connection for first-time model download

**Issue**: Text not being detected
- **Solution**: Lower `TEXT_CONFIDENCE_THRESHOLD` in config.py or use `--confidence` flag

**Issue**: Too much/little being masked
- **Solution**: Adjust `TEXT_EXPANSION_PIXELS` in config.py or use `--expansion` flag

**Issue**: Poor inpainting quality
- **Solution**: Try different `INPAINT_METHOD` ('telea' vs 'ns') or adjust `INPAINT_RADIUS`

## License

This project is provided as-is for medical image anonymization purposes.

