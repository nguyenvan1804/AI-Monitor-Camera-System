import io
import cv2
import numpy as np
from PIL import Image
from typing import Union, Tuple
import logging
from skimage import exposure, restoration

logger = logging.getLogger(__name__)


def preprocess_image(
    image_data: Union[bytes, str, np.ndarray],
    target_size: Tuple[int, int] = None
) -> np.ndarray:
    """
    Preprocess image for model inference
    
    Args:
        image_data: Input image (bytes, file path, or numpy array)
        target_size: Optional target size (width, height)
        
    Returns:
        Preprocessed image as numpy array (RGB format)
    """
    try:
        # Convert bytes to image
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data))
            image = np.array(image.convert('RGB'))
        
        # Load image from path
        elif isinstance(image_data, str):
            image = cv2.imread(image_data)
            if image is None:
                raise ValueError(f"Failed to load image from path: {image_data}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Use numpy array directly
        elif isinstance(image_data, np.ndarray):
            image = image_data
            # Ensure RGB format
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:  # RGBA
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        else:
            raise ValueError(f"Unsupported image type: {type(image_data)}")
        
        # Resize if target size is specified
        if target_size is not None:
            image = cv2.resize(image, target_size)
        
        logger.debug(f"Preprocessed image shape: {image.shape}")
        return image
        
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        raise


def validate_image(image_bytes: bytes, max_size: int = 10 * 1024 * 1024) -> bool:
    """
    Validate image size and format
    
    Args:
        image_bytes: Image data as bytes
        max_size: Maximum allowed size in bytes
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    # Check size
    if len(image_bytes) > max_size:
        raise ValueError(f"Image size exceeds maximum allowed size of {max_size} bytes")
    
    # Check if valid image
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        return True
    except Exception as e:
        raise ValueError(f"Invalid image format: {str(e)}")


def resize_image(image: np.ndarray, max_size: int = 1280) -> np.ndarray:
    h, w = image.shape[:2]
    
    if max(h, w) <= max_size:
        return image
    
    if h > w:
        new_h = max_size
        new_w = int(w * (max_size / h))
    else:
        new_w = max_size
        new_h = int(h * (max_size / w))
    
    return cv2.resize(image, (new_w, new_h))


def check_image_quality(image: np.ndarray, min_brightness: float = 50.0, min_contrast: float = 30.0, min_sharpness: float = 50.0) -> bool:

    # Convert to grayscale nếu ảnh là RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    # 1️⃣ Brightness
    brightness = np.mean(gray)

    # 2️⃣ Contrast
    contrast = np.max(gray) - np.min(gray)

    # 3️⃣ Sharpness (biến thể Laplacian)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    if brightness < min_brightness or contrast < min_contrast or sharpness < min_sharpness:
        logger.warning(f"❌ Low quality image: brightness={brightness:.2f}, contrast={contrast:.2f}, sharpness={sharpness:.2f}")
        return False

    logger.debug(f"✅ Image quality OK: brightness={brightness:.2f}, contrast={contrast:.2f}, sharpness={sharpness:.2f}")
    return True

def auto_resize_for_inference(image: np.ndarray, target_width: int = 640, target_height: int = 480) -> np.ndarray:
    h, w = image.shape[:2]

    # Kiểm tra nếu ảnh quá nhỏ
    if w < target_width or h < target_height:
        raise ValueError(
            f"Image too small for inference: got ({w}x{h}), "
            f"minimum required ({target_width}x{target_height})"
        )

    # Nếu ảnh lớn hơn => resize về đúng kích thước yêu cầu
    try:
        resized = cv2.resize(image, (target_width, target_height))
        logger.debug(f"Resized image from ({w}, {h}) to ({target_width}, {target_height})")
        return resized
    except Exception as e:
        logger.error(f"Error resizing image: {str(e)}")
        raise ValueError("Failed to resize image for inference")
