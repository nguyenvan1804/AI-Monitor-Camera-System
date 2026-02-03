"""
Application settings using Pydantic
"""

from pydantic_settings import BaseSettings
from typing import List
from functools import lru_cache

class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Application
    APP_NAME: str = "DATN Pose Estimation API"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    
    # API
    API_HOST: str = "0.0.0.0"  
    API_PORT: int = 8000
    
    # Model
    # MODEL_PATH: str = "models/best.pt" 
    MODEL_PATH: str = "models/yolo-pose11n.onnx" 
    DEVICE: str = "cpu"  # cpu or cuda
    
    # Inference Parameters
    CONFIDENCE_THRESHOLD: float = 0.5
    IOU_THRESHOLD: float = 0.8
    MAX_DETECTIONS: int = 100
    
    # Image Processing
    MAX_IMAGE_SIZE: int = 10 * 1024 * 1024 
    
    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000"]

    class Config:
        env_file = ".env"
        case_sensitive = True

    # 👉 Thêm dòng này:
    GEMINI_API_KEY: str

@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
 