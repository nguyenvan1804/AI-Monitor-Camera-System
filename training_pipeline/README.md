# Training Pipeline

This directory contains scripts and utilities for training pose estimation models.

## Structure

```
training_pipeline/
├── train.py              # Main training script
├── config/               # Training configurations
├── data/                 # Dataset preparation scripts
└── utils/                # Training utilities
```

## Usage

### 1. Prepare Dataset

```bash
python prepare_dataset.py --input /path/to/coco --output /path/to/processed
```

### 2. Train Model

```bash
python train.py --config config/yolov8_pose.yaml --epochs 100
```

### 3. Evaluate Model

```bash
python evaluate.py --model models/best.pt --data val.yaml
```

## Training Configuration

Example configuration:
```yaml
model: yolov8s-pose.pt
data: coco-pose.yaml
epochs: 100
batch: 16
imgsz: 640
device: 0
```

## Dataset Format

The training pipeline expects COCO format for pose estimation:
- Images
- Annotations with keypoints (17 keypoints in COCO format)
- Bounding boxes

## TODO

- [ ] Implement training script
- [ ] Add data augmentation
- [ ] Add validation metrics
- [ ] Add training visualization
- [ ] Add model export utilities

