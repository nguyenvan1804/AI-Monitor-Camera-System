"""
Inference service tests
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock

from app.services.preprocessing import preprocess_image, validate_image
from app.services.postprocessing import postprocess_results, calculate_angle
from app.config.config_model import ModelConfig


def test_model_config_default():
    """Test default model configuration"""
    config = ModelConfig()
    assert config.confidence == 0.25
    assert config.iou == 0.45
    assert config.max_det == 100
    assert config.device == "cpu"


def test_model_config_custom():
    """Test custom model configuration"""
    config = ModelConfig(
        confidence=0.5,
        iou=0.6,
        max_det=50,
        device="cuda"
    )
    assert config.confidence == 0.5
    assert config.iou == 0.6
    assert config.max_det == 50
    assert config.device == "cuda"


def test_preprocess_image_numpy():
    """Test preprocessing numpy array"""
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = preprocess_image(image)
    assert result.shape == (480, 640, 3)
    assert result.dtype == np.uint8


def test_calculate_angle():
    """Test angle calculation"""
    p1 = np.array([0, 1])
    p2 = np.array([0, 0])
    p3 = np.array([1, 0])
    
    angle = calculate_angle(p1, p2, p3)
    assert abs(angle - 90.0) < 0.1  # Should be 90 degrees


def test_validate_image_size():
    """Test image size validation"""
    small_image = b"x" * 100
    assert validate_image(small_image, max_size=1000) is True
    
    with pytest.raises(ValueError):
        large_image = b"x" * 2000
        validate_image(large_image, max_size=1000)

