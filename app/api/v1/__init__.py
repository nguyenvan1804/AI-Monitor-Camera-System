"""
API v1 package
"""

from fastapi import APIRouter

from .base import router as base_router
from .pose_detector import router as pose_router
from .pose_classification import router as classify_router
from .pose_video import router as pose_video_router

api_router = APIRouter()

api_router.include_router(base_router)                 
api_router.include_router(pose_router, prefix="/yolo")
api_router.include_router(classify_router, prefix="/classify")
api_router.include_router(pose_video_router, prefix="/video")

__all__ = ["api_router"]
