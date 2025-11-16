# Quick Start Guide

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **First run will download EasyOCR models** (automatic, ~100MB)

## Basic Usage

1. **Create input and output folders:**
   ```bash
   mkdir input_dicoms output_dicoms
   ```

2. **Place your DICOM files in `input_dicoms/`**

3. **Run the anonymizer:**
   ```bash
   python phi_anonymizer.py input_dicoms output_dicoms
   ```

4. **Find anonymized files in `output_dicoms/`**

## What It Does

- ✅ Reads all `.dcm` files from input folder
- ✅ Detects text using OCR (EasyOCR)
- ✅ Identifies PHI keywords (Name, Patient ID, DOB, MRN, etc.)
- ✅ Creates pixel-accurate masks for text regions
- ✅ Inpaints masked regions to remove text naturally
- ✅ Saves anonymized DICOMs with same filenames

## Customization

Edit `config.py` to:
- Add/remove PHI keywords
- Adjust OCR confidence threshold
- Change mask expansion size
- Switch inpainting method

## Troubleshooting

**No text detected?**
- Lower `TEXT_CONFIDENCE_THRESHOLD` in `config.py`
- Or use: `python phi_anonymizer.py input_dicoms output_dicoms --confidence 0.3`

**Too much/little masked?**
- Adjust `TEXT_EXPANSION_PIXELS` in `config.py`
- Or use: `python phi_anonymizer.py input_dicoms output_dicoms --expansion 5`

**Slow processing?**
- First run downloads models (one-time)
- Processing time depends on image size and text amount
- Consider processing smaller batches

