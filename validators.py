"""
validators.py
Input validation functions for images and questions.
"""

import logging
from PIL import Image
from typing import Tuple, Optional
from config import Config

logger = logging.getLogger(__name__)


def validate_image(image: Image.Image) -> Tuple[bool, Optional[str]]:
    """
    Validate image size and format.
    
    Args:
        image: PIL Image object
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        width, height = image.size
        
        # Check minimum size
        if width < Config.MIN_IMAGE_SIZE[0] or height < Config.MIN_IMAGE_SIZE[1]:
            return False, f"Image too small. Minimum size: {Config.MIN_IMAGE_SIZE}"
        
        # Resize if too large (don't reject)
        if width > Config.MAX_IMAGE_SIZE[0] or height > Config.MAX_IMAGE_SIZE[1]:
            logger.info(f"Resizing large image from {width}x{height}")
            image.thumbnail(Config.MAX_IMAGE_SIZE, Image.Resampling.LANCZOS)
        
        return True, None
        
    except Exception as e:
        logger.error(f"Error validating image: {e}")
        return False, f"Invalid image: {str(e)}"


def validate_question(question: Optional[str]) -> Tuple[bool, Optional[str]]:
    """
    Validate question text.
    
    Args:
        question: User's question text
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not question:
        return False, "Please provide a question."
    
    question = question.strip()
    
    if len(question) < 3:
        return False, "Question too short. Please ask a complete question."
    
    if len(question) > 500:
        return False, "Question too long. Please keep it under 500 characters."
    
    return True, None
