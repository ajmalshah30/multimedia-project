# PRNU-based Image Tampering Localization

This repository contains the implementation of two image forensic methods for image tampering detection and localization, developed as part of the Multimedia Security course project.

The project implements and compares:
1. PRNU-based localization (camera fingerprint method, based on Lab 4)
2. Feature-based localization method proposed in the reference paper:
   "A feature-based approach for image tampering detection and localization"

Both methods are evaluated on the CheapFakes dataset using pixel-level ground-truth masks.

---

## Repository Structure

.
├── fingerprints/        # Estimated PRNU fingerprints (generated)
├── paper_models/        # Trained models for the paper-based method (generated)
├── results/             # Localization results and visualizations
├── src/                 # Utility functions from Lab 4
├── prnu_project.py      # Main script (training, evaluation, demo)
├── requirements.txt     # Python dependencies
├── LAB4_PRNU.ipynb      # Original Lab 4 notebook
└── EXERCISES_SOL.ipynb  # Provided lab solutions

Note: The dataset and the virtual environment are not included in this repository.

---

## Dataset

This project requires the CheapFakes dataset, organized as:

dataset_cheapfakes/
├── flat-camera-1/
├── flat-camera-2/
├── flat-camera-3/
├── flat-camera-4/
├── dev-dataset-forged/
└── dev-dataset-maps/

---

## Environment Setup

### 1. Create a virtual environment

python -m venv .venv

Activate it:

Windows:
.venv\Scripts\activate

Linux / macOS:
source .venv/bin/activate

---

### 2. Install dependencies

pip install -r requirements.txt

---

## Running the Project

Execution is controlled inside prnu_project.py using three switches:

RUN_ESTIMATE = True   # Train camera fingerprints / paper models
RUN_EVAL     = True   # Evaluate forged images and compute F1-score
RUN_GRADIO   = False  # Launch Gradio demo (optional)

Run the script with:

python prnu_project.py

---

## Output

For each forged image, the following are generated:
- Forged image
- Ground-truth mask
- Correlation / score map
- Predicted tampering mask
- F1-score

All results are saved in the results/ directory.

---

## References

- Multimedia Security – Lab 4 (PRNU analysis)
- A feature-based approach for image tampering detection and localization

---

## Author

Ajmal Shah
MSc Cybersecurity – University of Trento
