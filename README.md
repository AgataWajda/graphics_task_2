# 📸 Image Quality Analysis & Enhancement

This Python project is designed to analyze the exposure and quality of a remote image using histogram metrics and automatically enhance images identified as defective using Adaptive Histogram Equalization (CLAHE).

## Features

The script executes the following key tasks:

1.  **Image Fetching:** Downloads a remote image from a predefined URL.
2.  **Histogram Analysis:** Calculates and displays histograms for:
    * Grayscale Channel (overall exposure).
    * RGB Channels (Red, Green, Blue). 
3.  **Exposure Quality Evaluation:** Assesses the image quality based on histogram analysis and assigns a final score (out of 100). The analysis checks for:
    * **Shadow/Highlight Clipping:** Measures the percentage of pixels clustered at the extremes (0 or 255).
    * **Exposure Centering:** Determines if the image is severely under- or overexposed.
4.  **Conditional Enhancement:** If the image quality score falls below a set threshold (e.g., < 80/100), the script applies **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to improve dynamic range and contrast, displaying the original and enhanced images side-by-side.

## Requirements

The project requires the following Python libraries:

* `requests`
* `numpy`
* `opencv-python` (`cv2`)
* `matplotlib`

## How to Run

### 1. Install Dependencies

Install the required packages using pip:

```bash
python -m pip install --upgrade pip
python -m pip install --user requests numpy opencv-python matplotlib
