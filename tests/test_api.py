"""
API endpoint tests
"""

import pytest
from fastapi.testclient import TestClient
from app.main import create_app


@pytest.fixture
def client():
    """Create test client"""
    app = create_app()
    return TestClient(app)


def test_root_endpoint(client):
    """Test root endpoint"""
    response = client.get("/api/v1/")
    assert response.status_code == 200
    assert "message" in response.json()
    assert "version" in response.json()


def test_health_endpoint(client):
    """Test health check endpoint"""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "model_loaded" in data


def test_info_endpoint(client):
    """Test info endpoint"""
    response = client.get("/api/v1/info")
    assert response.status_code == 200
    data = response.json()
    assert "app_name" in data
    assert "version" in data
    assert "model_path" in data


def test_pose_detection_no_file(client):
    """Test pose detection without file"""
    response = client.post("/api/v1/pose/detect")
    assert response.status_code == 422  # Validation error


def test_pose_detection_invalid_file(client):
    """Test pose detection with invalid file"""
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/api/v1/pose/detect", files=files)
    assert response.status_code in [400, 500]

