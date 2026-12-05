# Sheet Music Scanner Using CRNN & YOLO

A deep learning system that converts sheet music images and PDFs into playable music.
YOLOv8 detects each staff on the page, a CRNN recognizes the musical symbols on every staff,
and the predicted symbols are converted into an MEI/MIDI file.

This is a team project from the Machine Learning course (Fall 2024) at National Tsing Hua University.

📄 **Report:** [Sheet Music Scanner Using CRNN and YOLO (PDF)](report/Sheet_Music_Scanner_Report.pdf)

## Highlights

- **92.47% sequence accuracy** and **0.89% symbol error rate (SER)** for CRNN symbol recognition with semantic labeling
- Recognizes notes, rests, accidentals, clefs, key signatures, time signatures, and bar lines in monophonic and polyphonic music
- Trained on **87,678** automatically labeled image–label pairs generated from MuseScore scores
- Training with Gaussian-noise augmentation lowers SER on noisy images from 65.39% to 0.89%
- YOLOv8n staff detection reaches 87.5% average confidence (average IoU 0.353)

## Pipeline

```
Score image / PDF
   │
   ▼
YOLOv8 staff detection ──► one cropped image per staff
   │
   ▼
CRNN symbol recognition ──► semantic label sequence
   │
   ▼
Label-to-MEI conversion ──► MEI / MIDI music file
```

## Team

| Member | Contribution |
| --- | --- |
| Liang-Yu Cheng | CRNN model training, preprocessing templates, YOLO evaluation, postprocessing for music generation |
| Po-Chen Liu | MusicXML measure splitting, music-theory consulting, evaluation of generated music |
| Chi-Yu Hsieh | YOLO research and implementation |
| Yun-En Chung | Image cropping fixes, data preprocessing, final presentation |
| Chun-Hung Wu | Measure splitting and image cropping fixes, data preprocessing, CRNN evaluation |
| **Chi-Lun Chen** | **Developed the automated labeling program for the CRNN dataset** |

All members collected the dataset and worked on the proposal and video presentation.

> This repository is a fork of the team's original repository, maintained by Chi-Lun Chen with the final report added.

---

## Environment Setup

### Installation

```bash
git clone https://github.com/benjamin9328/sheet-music-scanner.git
cd sheet-music-scanner
```

### WSL & PyTorch
We ran our experiments mostly on WSL Ubuntu 20.04 with PyTorch.
Setup notes: https://www.notion.so/12c40750f6e180789d30d0e918050818

### Package Dependencies
The project uses two separate Conda environments: Python 3.10 for CRNN training and data preprocessing, and Python 3.8 for YOLO training.

```bash
# CRNN environment
conda create -n crnn_torch python=3.10
conda activate crnn_torch
pip install -r crnn_requirements.txt

# YOLO environment
conda create -n yolo_env python=3.8
conda activate yolo_env
pip install -r yolo_requirements.txt
```

## Project Structure

```
sheet-music-scanner/
├── preprocess/     # Dataset generation and labeling scripts
├── model_train/    # CRNN training, evaluation, checkpoints, training records
├── yolo_train/     # YOLO staff detection training and testing
├── postprocess/    # Label-to-music conversion
├── final_demo/     # End-to-end demo: image → labels → music
└── report/         # Final report (PDF)
```

## Data Preprocessing

The `preprocess` directory contains the scripts that generate and label the CRNN dataset.

### Data Collection
Create two folders for the sheet music downloaded from MuseScore:
- `pdf/`: scores in PDF format
- `mxl/`: scores in MXL format

### Processing Pipeline
- `split_measure.py`: splits each score into individual measures in `.musicxml` format
- `xml2pdf.py`: converts the split measures from `.musicxml` to `.pdf`
- `crop_image.py`: converts the `.pdf` files into standardized 128-pixel-high `.png` images
- `semantic.py`: generates a `.semantic` label file for each image from the split MusicXML files
- `package.py`: organizes the dataset so that each folder holds one image and its label file
- `addnoise.py`: adds Gaussian noise to the images for data augmentation

Put all image folders into a single dataset folder. Optionally, run `addnoise.py` to create the noisy dataset.

Example dataset: https://drive.google.com/file/d/1RUyaMTYw3pbHBUAPmGhC7juB5oL9XsM0/view?usp=drive_link

## YOLO Model Training

The `yolo_train` directory contains the YOLO staff detector.

```
yolo_train/
├── data.yaml           # Dataset configuration
├── staff_detector.py   # StaffDetection class
├── yolo_train.py       # Training script
├── yolo_test.py        # Evaluation on the test set
└── yolo_crop.py        # Staff cropping and bounding-box evaluation
```

### Setup
1. Prepare the dataset in YOLO format. We annotated ours with Roboflow.
   - Roboflow project: https://app.roboflow.com/final-project-51vom/final-project-8fk6m/models
   - Google Drive copy: https://drive.google.com/drive/folders/1-Ix5zgGv9lMFO_YDPh75hWNG5DOYiHCm?usp=sharing
2. Place the dataset under `yolo_train/` and configure `data.yaml`:

```yaml
path: /path/to/dataset  # Dataset root directory
train: train/images     # Training images
val: val/images         # Validation images
test: test/images       # Test images

names:
  0: staff_line         # Class name
```

### Training
```bash
python yolo_train.py
```

### Testing
```bash
# Test on a single image (set model_path and image_path in yolo_crop.py first)
python yolo_crop.py

# Evaluate on the test set
python yolo_test.py
```

## CRNN Model Training

The `model_train` directory contains the CRNN implementation.

```
model_train/
├── train_crnn_semantic.py   # Train the CRNN with semantic labeling
├── train_crnn_agnostic.py   # Train the CRNN with agnostic labeling
├── semantic_test.py         # Evaluate the semantic model (SER and sequence accuracy)
├── test_agnostic.py         # Evaluate the agnostic model
├── checkpoints/             # Model checkpoints
└── training_progress/       # Training records and plots
```

To train with your own dataset, set `data_dir` at the bottom of `train_crnn_semantic.py` (default: `../primus`) and run:

```bash
python train_crnn_semantic.py
```

Training hyperparameters (epochs, batch size, early-stopping patience, learning rate) are set in `train_model()` in the same file. The script uses CUDA when it is available.

The script splits the dataset into training, validation, and test sets and saves the split in `dataset_splits_{datetime}.txt`, so the same test set can be used for evaluation. To evaluate the trained model:

```bash
# Update the split file name, checkpoint path, and test dataset directory in the script first
python semantic_test.py
```

## Postprocessing

The `postprocess` directory converts the predicted labels into a music file (`.mei`):

```bash
python semantic2mei.py [--input_dir DIR] [--output_dir DIR] [--bpm TEMPO] [--num_parts PARTS]
```

Defaults:
- `input_dir`: `stave_semantic_results` (CRNN results for each staff)
- `output_dir`: `midi_results`
- `bpm`: 120.0
- `num_parts`: 1 (number of voice parts)

Example:
```bash
python semantic2mei.py --bpm 140 --num_parts 4
```

## End-to-End Demo

The `final_demo` directory runs the full pipeline on a score image:

1. `yolo_crop.py` detects and crops each staff.
2. `score_yolo_crnn.py` runs the CRNN on every cropped staff and collects the labels.
3. `semantic2mei.py` converts the labels into music.

```bash
python yolo_crop.py --image PATH
python score_yolo_crnn.py
python semantic2mei.py [--input_dir DIR] [--output_dir DIR] [--bpm TEMPO] [--num_parts PARTS]
```

## Contact

Chi-Lun Chen — chilunchen28`gmail.com
