from fastapi import APIRouter, Depends
from app.models.schemas import HealthResponse
from app.settings import Settings, get_settings

router = APIRouter(tags=["Base"])


@router.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "DATN Pose Estimation API",
        "version": "0.1.0",
        "docs": "/docs"
    }


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)):
    from app.main import model
    
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        model_loaded=model.is_loaded() if model else False,
        model_info=model.model_info if model else {}
    )


@router.get("/info", response_model=dict)
async def get_info(settings: Settings = Depends(get_settings)):
    return {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "model_path": settings.MODEL_PATH,
        "device": settings.DEVICE,
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        "iou_threshold": settings.IOU_THRESHOLD,
    }

