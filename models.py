"""
models.py
Model loading and management for VQA system.
"""

import torch
import logging
import os
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import CLIPProcessor, CLIPModel
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import Config

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages model loading, caching, and lifecycle"""
    
    def __init__(self, device):
        self.device = device
        self.blip_processor = None
        self.blip_model = None
        self.clip_processor = None
        self.clip_model = None
        self.llm_tokenizer = None
        self.llm_model = None
        self.llm_client = None
        self._load_models()
    
    def _load_models(self):
        """Load all required models with error handling"""
        try:
            logger.info("Loading BLIP model...")
            self.blip_processor = BlipProcessor.from_pretrained(
                Config.BLIP2_MODEL
            )
            self.blip_model = BlipForConditionalGeneration.from_pretrained(
                Config.BLIP2_MODEL,
                torch_dtype=torch.float32
            ).to(self.device)
            
            logger.info("[OK] BLIP loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load BLIP: {e}")
            raise RuntimeError(f"Could not load BLIP model '{Config.BLIP2_MODEL}'. "
                             f"Check your internet connection or try a different model.") from e
        
        try:
            logger.info("Loading CLIP model...")
            self.clip_processor = CLIPProcessor.from_pretrained(
                Config.CLIP_MODEL
            )
            self.clip_model = CLIPModel.from_pretrained(
                Config.CLIP_MODEL
            ).to(self.device)
            logger.info("[OK] CLIP loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load CLIP: {e}")
            raise RuntimeError(f"Could not load CLIP model '{Config.CLIP_MODEL}'.") from e
        
        # Load LLM (API or local)
        if Config.USE_API_LLM:
            try:
                logger.info(f"Initializing {Config.LLM_PROVIDER.upper()} API for LLM...")
                
                # Get API key from environment or config
                api_key = Config.LLM_API_KEY or os.environ.get('GROQ_API_KEY') or os.environ.get('OPENAI_API_KEY')
                
                if not api_key:
                    logger.warning("No API key found! Please set GROQ_API_KEY environment variable")
                    logger.info("Falling back to local LLM...")
                    Config.USE_API_LLM = False
                else:
                    if Config.LLM_PROVIDER == "groq":
                        from groq import Groq
                        self.llm_client = Groq(api_key=api_key)
                    elif Config.LLM_PROVIDER == "openai":
                        from openai import OpenAI
                        self.llm_client = OpenAI(api_key=api_key)
                    
                    logger.info(f"[OK] {Config.LLM_PROVIDER.upper()} API initialized - Using {Config.LLM_MODEL}")
                    
            except Exception as e:
                logger.error(f"Failed to initialize API: {e}")
                logger.info("Falling back to local LLM...")
                Config.USE_API_LLM = False
        
        if not Config.USE_API_LLM:
            try:
                logger.info("Loading local TinyLlama for reasoning...")
                self.llm_tokenizer = AutoTokenizer.from_pretrained(
                    Config.LOCAL_LLM_MODEL,
                    trust_remote_code=True
                )
                self.llm_model = AutoModelForCausalLM.from_pretrained(
                    Config.LOCAL_LLM_MODEL,
                    trust_remote_code=True,
                    torch_dtype=torch.float32
                ).to(self.device)
                
                # Set pad token
                if self.llm_tokenizer.pad_token is None:
                    self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
                
                logger.info("[OK] Local TinyLlama loaded successfully")
                
            except Exception as e:
                logger.error(f"Failed to load local LLM: {e}")
                raise RuntimeError(f"Could not load LLM model '{Config.LOCAL_LLM_MODEL}'.") from e
    
    def get_models(self):
        """Return all loaded models"""
        return {
            'blip_processor': self.blip_processor,
            'blip_model': self.blip_model,
            'clip_processor': self.clip_processor,
            'clip_model': self.clip_model,
            'llm_tokenizer': self.llm_tokenizer,
            'llm_model': self.llm_model,
            'llm_client': self.llm_client
        }
