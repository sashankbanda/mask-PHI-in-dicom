# Process / User Flow

This document walks through the step-by-step process of using the DICOM PHI Anonymizer.

## Quick Start Flow

```mermaid
flowchart TD
    Start([User Starts]) --> Install[Install Dependencies]
    Install --> Prepare[Prepare DICOM Files]
    Prepare --> Run[Run Anonymizer]
    Run --> Check[Check Results]
    Check -->{Satisfied?}
    Check -->|No| Tune[Tune Configuration]
    Tune --> Run
    Check -->|Yes| Done([Complete])
    
    style Start fill:#e1f5ff
    style Done fill:#c8e6c9
    style Tune fill:#fff9c4
```

## Detailed Steps

### 1. Installation

```bash
# Install Python dependencies
pip install -r requirements.txt
```

**What happens:**
- Installs required packages (pydicom, opencv, easyocr, etc.)
- First run will download EasyOCR models (~100MB) automatically

### 2. Prepare Your Files

**Organize your DICOM files:**
```
project/
├── input_dicoms/     # Place your .dcm files here
└── output_dicoms/    # Anonymized files will appear here
```

**File requirements:**
- Files must have `.dcm` extension
- Standard DICOM format (DICOM Part 10)
- Can be single or multi-frame images

### 3. Configure (Optional)

Edit `config.py` to customize:

```python
# PHI keywords to detect
PHI_KEYWORDS = ["name", "patient id", "mrn", ...]

# Detection sensitivity
TEXT_CONFIDENCE_THRESHOLD = 0.2

# Mask precision
USE_PRECISE_TEXT_MASK = True

# Debug mode (generates preview images)
DEBUG_MODE = True
```

### 4. Run the Anonymizer

**Command line:**
```bash
python phi_anonymizer.py input_dicoms output_dicoms
```

**Programmatic:**
```python
from phi_anonymizer import DICOMPHIAnonymizer

anonymizer = DICOMPHIAnonymizer()
anonymizer.process_folder('input_dicoms', 'output_dicoms')
```

### 5. Processing Flow

```mermaid
sequenceDiagram
    participant User
    participant Anonymizer
    participant OCR
    participant Mask
    participant Inpaint
    participant Output

    User->>Anonymizer: Process folder
    Anonymizer->>Anonymizer: Read DICOM file
    Anonymizer->>OCR: Detect text
    OCR-->>Anonymizer: Text regions
    Anonymizer->>Anonymizer: Identify PHI
    Anonymizer->>Mask: Create precise mask
    Mask-->>Anonymizer: Text pixel mask
    Anonymizer->>Inpaint: Remove text
    Inpaint-->>Anonymizer: Inpainted image
    Anonymizer->>Anonymizer: Cleanup remaining traces
    Anonymizer->>Output: Save anonymized DICOM
    Output-->>User: Complete
```

### 6. Verify Results

**Check output files:**
- Files appear in `output_dicoms/` with same names
- Original files remain untouched
- If `DEBUG_MODE=True`, preview images in `output_previews/`

**Preview images (if debug enabled):**
- `{filename}_original.jpg` - Original image
- `{filename}_overlay.jpg` - Detected text highlighted in blue
- `{filename}_masked.jpg` - Final result

### 7. Troubleshooting

**Text not detected?**
```python
# Lower confidence threshold
TEXT_CONFIDENCE_THRESHOLD = 0.1
```

**Too much/little masked?**
```python
# Adjust expansion
TEXT_EXPANSION_PIXELS = 8
```

**Poor inpainting?**
```python
# Try different method
INPAINT_METHOD = 'telea'  # or 'ns'
INPAINT_RADIUS = 5
```

## Advanced Usage

### Single File Processing

```python
anonymizer = DICOMPHIAnonymizer()
anonymizer.process_dicom('input.dcm', 'output.dcm')
```

### Custom Configuration

```python
anonymizer = DICOMPHIAnonymizer(
    confidence_threshold=0.3,
    expansion_pixels=5,
    inpaint_method='ns',
    inpaint_radius=4
)
```

### Debug Mode

Enable in `config.py`:
```python
DEBUG_MODE = True
DEBUG_OUTPUT_FOLDER = "output_previews"
```

This generates visual previews showing:
- What text was detected
- Where masks were applied
- Final inpainting results

## Output Structure

```
output_dicoms/
├── scan_001.dcm      # Anonymized
├── scan_002.dcm      # Anonymized
└── scan_003.dcm      # Anonymized

output_previews/      # If DEBUG_MODE=True
├── scan_001_original.jpg
├── scan_001_overlay.jpg
├── scan_001_masked.jpg
└── ...
```

## Best Practices

1. **Test First**: Process a few files before batch processing
2. **Use Debug Mode**: Visualize what's being detected
3. **Check Results**: Verify text removal and image quality
4. **Backup Originals**: Keep original files safe
5. **Tune Parameters**: Adjust config for your specific images

## Common Workflows

### Research Dataset Preparation

```mermaid
graph LR
    A[Raw DICOMs] --> B[Anonymize]
    B --> C[Verify Quality]
    C --> D{Good?}
    D -->|Yes| E[Dataset Ready]
    D -->|No| F[Adjust Config]
    F --> B
    
    style E fill:#c8e6c9
    style F fill:#fff9c4
```

### Production Pipeline

```mermaid
graph TD
    A[New DICOMs Arrive] --> B[Auto-Anonymize]
    B --> C[Quality Check]
    C --> D[Archive]
    C --> E[Alert if Issues]
    
    style D fill:#c8e6c9
    style E fill:#ffcccc
```

---

**Next:** Learn about the [Pipeline](PIPELINE.md) to understand what happens behind the scenes.

