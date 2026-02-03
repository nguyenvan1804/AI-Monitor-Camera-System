"""
FastAPI application entry point
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.settings import get_settings
from app.constants import API_V1_PREFIX
from app.models.yolo_pose_loader import YoloPose
from app.models.yolo_classify_loader import YoloPoseClassify
from app.services.inference import InferenceService
from app.api.v1 import api_router  

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model and service instances
# model: YoloPose = None
model: YoloPoseClassify = None
inference_service: InferenceService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for FastAPI app
    Load model on startup, cleanup on shutdown
    """
    global model, inference_service
    
    settings = get_settings()
    
    try:
        # Load model on startup
        logger.info("Loading YOLO-Pose model...")
        model = YoloPose(
            model_path=settings.MODEL_PATH,
            device=settings.DEVICE
        )
        model.load()
        
        # Initialize inference service
        inference_service = InferenceService(model)
        
        logger.info("Model loaded successfully!")
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning("API will start but inference endpoints will not work")
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down...")


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application
    
    Returns:
        Configured FastAPI app
    """
    settings = get_settings()
    
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        # description="AI Computer Vision API for Pose Estimation using YOLO-Pose",
        description = "AI Image Classification API using YOLO",
        lifespan=lifespan
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS or ["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.include_router(api_router, prefix=API_V1_PREFIX)
    
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG
    )
