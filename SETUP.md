# Setup Guide

## Prerequisites

- Python 3.10+
- pip
- (Optional) Docker

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd datn-2026
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
make install
# or
pip install -r requirements.txt
```

### 4. Download YOLO-Pose model

```bash
make download-model
```

Or manually:
```bash
mkdir -p models
python -c "from ultralytics import YOLO; model = YOLO('yolov11n-pose.pt')"
mv yolov8s-pose.pt models/
```

### 5. Configure environment

Copy `.env` and adjust settings if needed:
```bash
cp .env .env.local
# Edit .env.local with your settings
```

### 6. Run the application

```bash
make run
# or
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 7. Access the API

- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/api/v1/health

## Docker Setup

### Build and run with Docker

```bash
# Build image
make docker-build

# Run container
make docker-run
```

### Using Docker Compose

```bash
# Production
docker-compose up api

# Development (with hot reload)
docker-compose up api-dev
```

## Testing

```bash
make test
# or
pytest tests/ -v
```

## Development

```bash
# Install dev dependencies
make dev

# Format code
make format

# Run linter
make lint

# Clean cache
make clean
```

## API Usage

### Detect pose in single image

```bash
curl -X POST "http://localhost:8000/api/v1/pose/detect" \
  -F "file=@/path/to/image.jpg" \
  -F "confidence=0.25" \
  -F "iou=0.45"
```

### Python example

```python
import requests

url = "http://localhost:8000/api/v1/pose/detect"
files = {"file": open("image.jpg", "rb")}
data = {"confidence": 0.25, "iou": 0.45}

response = requests.post(url, files=files, data=data)
print(response.json())
```

## Troubleshooting

### Model not loading

- Make sure model file exists in `models/yolov11n-pose.pt`
- Check DEVICE setting in `.env` (use "cpu" if no GPU)

### Import errors

- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Activate virtual environment

### Port already in use

- Change API_PORT in `.env`
- Or kill process using port 8000: `lsof -ti:8000 | xargs kill -9`

## Project Structure

```
datn-2026/
├── app/                    # Main application
│   ├── api/               # API endpoints
│   ├── config/            # Configuration
│   ├── models/            # Model loading & schemas
│   ├── services/          # Business logic
│   └── main.py           # FastAPI app
├── tests/                 # Tests
├── models/                # Model checkpoints
├── data/                  # Data files
├── requirements.txt       # Dependencies
├── Dockerfile            # Docker config
└── Makefile              # Common commands
```

