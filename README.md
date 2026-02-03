# DATN-2026 - Pose Estimation API

AI Computer Vision project for pose estimation using FastAPI and YOLO-Pose.

## 🚀 Features

- **Real-time Pose Estimation** using YOLOv8-Pose
- **REST API** built with FastAPI
- **17 Keypoint Detection** (COCO format)
- **Batch Processing** support
- **Docker Support** for easy deployment
- **Comprehensive Testing** suite
- **Well-documented** API with Swagger UI

## 📋 Requirements

- Python 3.10+
- FastAPI
- Ultralytics YOLO
- OpenCV
- PyTorch

## 🛠️ Installation

### Quick Setup

```bash
# Clone repository
git clone <repository-url>
cd datn-2026

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies and download model
make setup
```

### Manual Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Download YOLO-Pose model
mkdir -p models
python -c "from ultralytics import YOLO; YOLO('yolov11n-pose.pt')"
mv yolov11n-pose.pt models/

# Copy environment file
cp .env.example .env
```

## 🏃 Running the Application

### Local Development
### start FastAPI
```bash
source venv/bin/activate
make run
# or
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
### start front end
```bash
cd front-end
npm start 
```

### Using Docker

```bash
# Build and run
make docker-build
make docker-run

# Or use docker-compose
docker-compose up api
```

### Access the API

- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/api/v1/health

## 📖 API Usage

### Detect Pose

```bash
curl -X POST "http://localhost:8000/api/v1/pose/detect" \
  -F "file=@image.jpg" \
  -F "confidence=0.25" \
  -F "iou=0.45"
```

### Python Example

```python
import requests

url = "http://localhost:8000/api/v1/pose/detect"
files = {"file": open("image.jpg", "rb")}
data = {"confidence": 0.25}

response = requests.post(url, files=files, data=data)
result = response.json()

print(f"Detected {result['num_detections']} people")
for detection in result['detections']:
    print(f"Person {detection['person_id']}: confidence {detection['confidence']:.2f}")
    for kpt in detection['keypoints']:
        print(f"  {kpt['name']}: ({kpt['x']:.1f}, {kpt['y']:.1f})")
```

## 🧪 Testing

```bash
# Run all tests
make test

# Run specific test file
pytest tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=app --cov-report=html
```

## 📁 Project Structure

```
datn-2026/
├── app/                          # Main application
│   ├── api/                      # API endpoints
│   │   └── v1/
│   │       ├── base.py          # Health check & info
│   │       └── pose_detector.py # Pose detection endpoints
│   ├── config/                   # Configuration
│   │   ├── config.py            # Path config
│   │   └── config_model.py      # Model parameters
│   ├── models/                   # Models & schemas
│   │   ├── yolo_pose_loader.py  # YOLO model loader
│   │   └── schemas.py           # Pydantic schemas
│   ├── services/                 # Business logic
│   │   ├── inference.py         # Inference service
│   │   ├── preprocessing.py     # Image preprocessing
│   │   ├── postprocessing.py    # Result processing
│   │   └── utils.py             # Utilities
│   ├── constants.py              # Constants
│   ├── settings.py               # Settings management
│   └── main.py                   # FastAPI application
├── tests/                        # Tests
│   ├── test_api.py              # API tests
│   ├── test_inference.py        # Inference tests
│   └── test_anothers_model.py   # Other model tests
├── models/                       # Model checkpoints
│   └── yolov8s-pose.pt          # YOLO-Pose model
├── data/                         # Data files
├── training_pipeline/            # Training scripts
├── roboflow_pipeline/            # Roboflow annotation tools
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Docker configuration
├── docker-compose.yml            # Docker Compose config
├── Makefile                      # Common commands
└── README.md                     # This file
```

## 🔧 Configuration

Edit `.env` file to configure the application:

```env
# Model Configuration
MODEL_PATH=models/yolov8s-pose.pt
DEVICE=cpu  # or cuda

# Inference Parameters
CONFIDENCE_THRESHOLD=0.25
IOU_THRESHOLD=0.45
MAX_DETECTIONS=100
```

## 🎯 Keypoints Detected (COCO Format)

The API detects 17 keypoints for each person:

1. Nose
2. Left Eye / Right Eye
3. Left Ear / Right Ear
4. Left Shoulder / Right Shoulder
5. Left Elbow / Right Elbow
6. Left Wrist / Right Wrist
7. Left Hip / Right Hip
8. Left Knee / Right Knee
9. Left Ankle / Right Ankle

## 🐳 Docker Commands

```bash
# Build image
docker build -t datn-pose-api:latest .

# Run container
docker run -p 8000:8000 -v $(PWD)/models:/app/models datn-pose-api:latest

# Development with hot reload
docker-compose up api-dev
```

## 📚 Documentation

- See [SETUP.md](SETUP.md) for detailed setup instructions
- See [training_pipeline/README.md](training_pipeline/README.md) for training info
- See [roboflow_pipeline/README.md](roboflow_pipeline/README.md) for annotation tools

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License.

## 👥 Authors

- DATN 2026 Team

## 🙏 Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [FastAPI](https://fastapi.tiangolo.com/)
- [COCO Dataset](https://cocodataset.org/)

## ERROR
```bash
# Lỗi Can't get attribute 'C3k2' on ultralytics.nn.modules.block
pip install git+https://github.com/ultralytics/ultralytics.git@main --upgrade        
```