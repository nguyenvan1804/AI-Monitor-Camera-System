.PHONY: help install dev run test clean docker-build docker-run lint format

help:
	@echo "Available commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make dev          - Install dev dependencies"
	@echo "  make run          - Run the application"
	@echo "  make test         - Run tests"
	@echo "  make lint         - Run linter"
	@echo "  make format       - Format code"
	@echo "  make clean        - Clean cache and build files"
	@echo "  make docker-build - Build Docker image"
	@echo "  make docker-run   - Run Docker container"

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements.txt
	pip install pytest pytest-asyncio httpx black flake8 mypy

run:
	uvicorn yolofastapi.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest tests/ -v

lint:
	flake8 app/ tests/ --max-line-length=120
	mypy app/ --ignore-missing-imports

format:
	black app/ tests/ --line-length=120

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf dist build

docker-build:
	docker build -t datn-pose-api:latest .

docker-run:
	docker run -p 8000:8000 -v $(PWD)/models:/app/models datn-pose-api:latest

docker-dev:
	docker build --target development -t datn-pose-api:dev .
	docker run -p 8000:8000 -v $(PWD):/app datn-pose-api:dev

download-model:
	@echo "Downloading YOLOv8 Pose model..."
	@mkdir -p models
	@python -c "from ultralytics import YOLO; YOLO('yolov8s-pose.pt')"
	@mv yolov8s-pose.pt models/

setup: install download-model
	@echo "Setup complete!"

