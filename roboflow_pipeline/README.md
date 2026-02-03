# Roboflow Pipeline

This directory contains scripts for working with Roboflow for pose annotation and dataset management.

## Overview

Roboflow is a computer vision platform that helps with:
- Dataset management
- Image annotation
- Data augmentation
- Model training
- Dataset versioning

## Setup

### 1. Create Roboflow Account

1. Sign up at https://roboflow.com
2. Create a new workspace
3. Get your API key from Account Settings

### 2. Install Roboflow

```bash
pip install roboflow
```

## Usage

### 1. Upload Dataset to Roboflow

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace().project("pose-estimation")

# Upload images
project.upload(
    image_path="path/to/images",
    annotation_path="path/to/annotations",
    num_workers=10
)
```

### 2. Download Annotated Dataset

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace().project("pose-estimation")

# Download in COCO format
dataset = project.version(1).download("coco-keypoint")
```

### 3. Export to YOLO Format

```bash
python export_roboflow.py --project pose-estimation --version 1 --format yolov8
```

## Scripts

### `upload_dataset.py`

Upload local dataset to Roboflow:

```bash
python upload_dataset.py \
  --api-key YOUR_API_KEY \
  --project pose-estimation \
  --images ./data/images \
  --annotations ./data/annotations
```

### `download_dataset.py`

Download dataset from Roboflow:

```bash
python download_dataset.py \
  --api-key YOUR_API_KEY \
  --project pose-estimation \
  --version 1 \
  --format coco-keypoint \
  --output ./datasets/
```

### `augment_dataset.py`

Apply augmentations using Roboflow:

```bash
python augment_dataset.py \
  --input ./data/images \
  --output ./data/augmented \
  --augmentations rotate,flip,brightness
```

## Annotation Format

Roboflow supports multiple formats:
- **COCO Keypoint**: For pose estimation
- **YOLO**: For object detection
- **Pascal VOC**: XML format
- **TensorFlow Object Detection**: TFRecord

## Integration with Training Pipeline

After downloading dataset from Roboflow:

```bash
# Download dataset
python roboflow_pipeline/download_dataset.py \
  --api-key YOUR_API_KEY \
  --project pose-estimation \
  --version 1 \
  --output ./datasets/pose_v1

# Convert to training format
python training_pipeline/prepare_data.py \
  --input ./datasets/pose_v1 \
  --output ./training_pipeline/data

# Train model
cd training_pipeline
python train.py --data data/pose.yaml --epochs 100
```

## Data Augmentation

Roboflow provides built-in augmentations:
- Rotation
- Flip (horizontal/vertical)
- Brightness adjustment
- Contrast adjustment
- Saturation
- Blur
- Noise
- Cutout

Configure in Roboflow UI or via API.

## Best Practices

1. **Organize images**: Use clear folder structure
2. **Version datasets**: Create new version for each update
3. **Quality control**: Review annotations before training
4. **Augmentation**: Use appropriate augmentations for pose
5. **Split data**: Use Roboflow's train/val/test split

## API Examples

### Upload and Annotate

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
workspace = rf.workspace()

# Create project
project = workspace.create_project(
    project_name="pose-estimation",
    project_type="keypoint-detection",
    annotation="pose-17"
)

# Upload images
project.upload_batch(
    image_paths=["img1.jpg", "img2.jpg"],
    batch_name="batch-1"
)
```

### Download and Use

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace().project("pose-estimation")

# Download latest version
dataset = project.version(1).download("coco-keypoint")

print(f"Dataset downloaded to: {dataset.location}")
print(f"Train images: {len(dataset.train)}")
print(f"Valid images: {len(dataset.valid)}")
print(f"Test images: {len(dataset.test)}")
```

## Resources

- [Roboflow Documentation](https://docs.roboflow.com/)
- [Roboflow Python SDK](https://docs.roboflow.com/python)
- [Pose Estimation Guide](https://blog.roboflow.com/pose-estimation/)

## TODO

- [ ] Implement upload script
- [ ] Implement download script
- [ ] Add format conversion utilities
- [ ] Add augmentation pipeline
- [ ] Add dataset validation
- [ ] Add visualization tools
