"""
config.py
Configuration settings for the Visual Question Answering system.
Centralizes all model parameters, paths, and system settings.
"""

import os
from typing import Dict, Any

class Config:
    """Configuration class for VQA system"""
    
    # Model Configuration
    # Using smaller BLIP model due to loading issues with BLIP-2 opt-2.7b
    BLIP2_MODEL = "Salesforce/blip-image-captioning-large"  # 447M params - more stable
    # BLIP2_MODEL = "Salesforce/blip2-opt-2.7b"  # Original but has loading issues
    CLIP_MODEL = "openai/clip-vit-base-patch32"
    
    # LLM Configuration (API-based)
    USE_API_LLM = True  # Set to False to use local LLM
    LLM_PROVIDER = "groq"  # groq, openai, anthropic
    LLM_MODEL = "llama-3.3-70b-versatile"  # Groq model name
    LLM_API_KEY = None  # Set via environment variable GROQ_API_KEY
    LOCAL_LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Fallback if API fails
    
    # Generation Parameters
    MAX_NEW_TOKENS = 64
    NUM_BEAMS = 5  # For beam search
    TEMPERATURE = 0.7
    TOP_P = 0.9
    TOP_K = 50
    
    # Processing Parameters
    MAX_IMAGE_SIZE = (800, 800)  # Maximum image dimensions
    MIN_IMAGE_SIZE = (224, 224)  # Minimum image dimensions
    
    # Explainability Settings
    HEATMAP_ALPHA = 0.4  # Overlay transparency
    IMAGE_ALPHA = 0.6
    GRAD_CAM_ENABLED = True
    
    # Performance Settings
    USE_CACHE = True
    BATCH_SIZE = 1
    LOW_CPU_MEM_USAGE = True
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = "vqa_app.log"
    
    # UI Settings
    SHARE_GRADIO = False
    SERVER_PORT = 7860
    MAX_QUESTION_LENGTH = 500
    
    # Paths
    CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
    
    # Confidence Thresholds
    LOW_CONFIDENCE_THRESHOLD = 0.3
    HIGH_CONFIDENCE_THRESHOLD = 0.7
    
    @classmethod
    def get_device_config(cls) -> Dict[str, Any]:
        """Get device-specific configuration"""
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        config = {
            "device": device,
            "dtype": torch.float16 if device == "cuda" else torch.float32,
            "device_map": "auto" if device == "cuda" else None,
        }
        return config
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist"""
        os.makedirs(cls.CACHE_DIR, exist_ok=True)
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)

# Create directories on import
Config.create_directories()
