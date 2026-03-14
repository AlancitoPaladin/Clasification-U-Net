# Classification U‑Net (Brain MRI)

A clean, portfolio‑ready project for **brain tumor classification** and **semantic segmentation** on MRI scans. It includes a CNN classifier for 4 classes and a full U‑Net segmentation toolkit (architecture, metrics, prediction utilities), plus dataset helpers and automated mask generation for rapid experimentation.

## Highlights
- **CNN classification** pipeline with callbacks, logs, and plots.
- **U‑Net segmentation** architecture with configurable components.
- **Custom metrics**: Dice, IoU, Precision, Recall.
- **Automated mask generation** (Otsu, Adaptive, K‑means, GrabCut, Watershed).
- **Dataset utilities** for validation and reduced balanced subsets.

## Quick Start
**Requirements**: Python 3.8+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Structure
Expected layout for **classification** and **segmentation**:
```
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

For **segmentation**, masks can be stored as:
- Same folder with `_mask` suffix
- A `masks/` subfolder
- Separate `images/` and `masks/` folders

Example (suffix `_mask`):
```
dataset/Training/glioma/
├── img001.jpg
├── img001_mask.jpg
└── img002.jpg
```

## Usage

### 1) Train the classifier
```bash
python train.py --data_dir dataset --epochs 50 --batch_size 32 --img_size 224
```
Optional:
- `--target_accuracy 0.95`
- `--max_time 60` (minutes)

Outputs are saved to `outputs_classification/run_YYYYMMDD_HHMMSS/`.

### 2) Validate dataset structure
```bash
python dataset_helper.py dataset --check
```

### 3) Generate masks automatically
```bash
python generate_masks.py dataset --output_dir dataset_with_masks --method kmeans
```
Methods: `otsu`, `adaptive`, `kmeans`, `grabcut`.

### 4) Create a reduced, balanced dataset
```bash
python create_reduced_dataset.py dataset --output_dir dataset_reduced --method kmeans
```

### 5) Run segmentation predictions
```bash
python predict.py --model_path /path/to/model.h5 --image_path /path/to/image.jpg
```

## Configuration
Centralized in `config.py`:
- `DataConfig`: image size, batch size, augmentation.
- `ModelConfig`: U‑Net parameters.
- `TrainingConfig`: hyperparameters and callbacks.
- `PredictionConfig`: thresholds and visualization.

## Project Layout
```
.
├── train.py                # Classification training
├── model.py                # U‑Net architecture
├── data_loader.py          # Segmentation data loader
├── metrics.py              # Custom metrics and losses
├── predict.py              # Inference and visualization
├── generate_masks.py       # Automatic mask generation
├── create_reduced_dataset.py
├── dataset_helper.py
├── custom_callbacks.py
├── config.py
└── requirements.txt
```

## Notes
- **Classification** is fully implemented in `train.py`.
- **Segmentation** provides the full toolkit (architecture + metrics + utilities). You can plug it into your own training loop or extend it for experiments.

## License
No license specified.
