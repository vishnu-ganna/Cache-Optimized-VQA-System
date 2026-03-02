"""
vqa_app.py
Advanced Visual Question Answering System using BLIP-2, CLIP, and Grad-CAM explainability.

This system provides:
- State-of-the-art visual question answering using BLIP-2
- CLIP-based grounding and similarity scoring
- Grad-CAM visualizations for model explainability
- Confidence scoring and answer validation
- Comprehensive error handling and logging

Usage:
  pip install -r requirements.txt
  python vqa_app.py
Then open the Gradio URL printed in the console.

Author: Visual AI Research Team
Date: November 2025
"""

import torch
from PIL import Image
import numpy as np
import io
import cv2
import logging
import os
import hashlib
from typing import Tuple, Optional, Dict, Any
from datetime import datetime
import warnings
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import CLIPProcessor, CLIPModel
from transformers import AutoTokenizer, AutoModelForCausalLM

import gradio as gr

from config import Config
from explain import grad_cam_for_clip_vit
from config import Config

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Get device configuration
device_config = Config.get_device_config()
device = device_config["device"]
dtype = device_config["dtype"]

logger.info(f"Using device: {device}")
logger.info(f"Using dtype: {dtype}")


# ======================== MODEL LOADING ========================

class ModelManager:
    """Manages model loading, caching, and lifecycle"""
    
    def __init__(self):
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
            ).to(device)
            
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
            ).to(device)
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
                ).to(device)
                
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

# Initialize models
logger.info("="*60)
logger.info("Initializing Visual Question Answering System")
logger.info("="*60)

try:
    model_manager = ModelManager()
    models = model_manager.get_models()
    blip_processor = models['blip_processor']
    blip_model = models['blip_model']
    clip_processor = models['clip_processor']
    clip_model = models['clip_model']
    llm_tokenizer = models['llm_tokenizer']
    llm_model = models['llm_model']
    llm_client = models['llm_client']
    logger.info("All models loaded successfully!")
except Exception as e:
    logger.critical(f"Failed to initialize models: {e}")
    raise


# ======================== HELPER FUNCTIONS ========================

def validate_image(image: Image.Image) -> Tuple[bool, Optional[str]]:
    """
    Validate image dimensions and format.
    
    Args:
        image: PIL Image object
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        width, height = image.size
        
        # Check if image is too small
        if width < Config.MIN_IMAGE_SIZE[0] or height < Config.MIN_IMAGE_SIZE[1]:
            return False, f"Image too small. Minimum size is {Config.MIN_IMAGE_SIZE}"
        
        # Resize if too large
        if width > Config.MAX_IMAGE_SIZE[0] or height > Config.MAX_IMAGE_SIZE[1]:
            logger.info(f"Resizing large image from {width}x{height}")
            image.thumbnail(Config.MAX_IMAGE_SIZE, Image.Resampling.LANCZOS)
        
        return True, None
        
    except Exception as e:
        return False, f"Invalid image format: {str(e)}"

def validate_question(question: str) -> Tuple[bool, Optional[str]]:
    """
    Validate question text.
    
    Args:
        question: User's question string
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not question or not question.strip():
        return False, "Question cannot be empty"
    
    if len(question) > Config.MAX_QUESTION_LENGTH:
        return False, f"Question too long. Maximum {Config.MAX_QUESTION_LENGTH} characters"
    
    return True, None

# ======================== IMAGE FEATURE CACHE ========================

# Global cache to store extracted image features  
image_feature_cache = {
    'description': None,
    'image_embeddings': None,
    'processed_image': None,
    'image_hash': None,  # Hash to detect image changes
    'timestamp': None
}

# ======================== IMAGE UTILITIES ========================

def compute_image_hash(image: Image.Image) -> str:
    """Compute a hash of the image to detect changes."""
    return hashlib.md5(image.tobytes()).hexdigest()

# ======================== CONFIDENCE SCORING ========================

def calculate_confidence(similarity_score: float, answer_length: int) -> Tuple[str, str]:
    """
    Calculate confidence level based on similarity score and answer characteristics.
    
    Args:
        similarity_score: CLIP similarity score
        answer_length: Length of generated answer
        
    Returns:
        Tuple of (confidence_level, confidence_description)
    """
    if similarity_score >= Config.HIGH_CONFIDENCE_THRESHOLD:
        level = "HIGH"
        desc = "The model is highly confident about this answer"
    elif similarity_score >= Config.LOW_CONFIDENCE_THRESHOLD:
        level = "MEDIUM"
        desc = "The model has moderate confidence about this answer"
    else:
        level = "LOW"
        desc = "The model has low confidence. Consider rephrasing your question"
    
    # Adjust based on answer length
    if answer_length < 3:
        desc += ". (Very short answer may indicate uncertainty)"
    
    return level, desc

def extract_image_features(image: Image.Image) -> Dict[str, Any]:
    """
    Extract comprehensive features from image at upload time.
    This includes: detailed description, CLIP embeddings, and processed image.
    Results are cached for fast question answering.
    
    Args:
        image: PIL Image object
        
    Returns:
        Dictionary with all extracted features
    """
    try:
        logger.info("[FEATURE EXTRACTION] Starting comprehensive image analysis...")
        
        # 1. Generate detailed description
        logger.info("[1/2] Generating detailed image description...")
        description = _generate_detailed_description(image)
        logger.info(f"[OK] Description: '{description[:100]}...'")
        
        # 2. Extract CLIP image embeddings (pre-compute for fast similarity)
        logger.info("[2/2] Extracting CLIP visual embeddings...")
        inputs = clip_processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = clip_model.get_image_features(**inputs)
            image_emb_norm = image_features / image_features.norm(dim=-1, keepdim=True)
        logger.info("[OK] Visual embeddings extracted")
        
        # Cache results
        features = {
            'description': description,
            'image_embeddings': image_emb_norm,
            'processed_image': image.copy(),
            'image_hash': compute_image_hash(image),
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info("[OK] Feature extraction complete! Ready for fast Q&A.")
        return features
        
    except Exception as e:
        logger.error(f"Error extracting features: {e}")
        return {
            'description': 'Unable to extract image features.',
            'image_embeddings': None,
            'processed_image': image,
            'timestamp': datetime.now().isoformat()
        }

def _generate_detailed_description(image: Image.Image) -> str:
    """
    Generate a detailed description of the image using BLIP-2.
    
    Args:
        image: PIL Image object
        
    Returns:
        Detailed description string
    """
    try:
        # Use PURE image captioning mode (NO TEXT PROMPT)
        # This forces BLIP to only describe visual content without adding background knowledge
        inputs = blip_processor(
            images=image,
            return_tensors="pt"
        ).to(device)
        
        with torch.inference_mode():
            generated_ids = blip_model.generate(
                **inputs,
                max_new_tokens=500,  # Very long for extremely detailed descriptions
                min_length=50,  # Higher minimum for comprehensive detail
                num_beams=5,
                length_penalty=1.5,  # Encourage longer descriptions
                repetition_penalty=2.0,  # VERY strong penalty against repetition/hallucination
                no_repeat_ngram_size=3,
                temperature=0.8,
                do_sample=False,
                early_stopping=True
            )
        
        # Decode description
        description = blip_processor.decode(generated_ids[0], skip_special_tokens=True)
        description = description.strip()
        
        # Remove common caption prefixes
        prefixes = [
            "a photo of ", "an image of ", "a picture of ", "a photograph of ",
            "this is a ", "this shows ", "the image shows ", "there is a ",
            "https://", "http://", "www."  # Remove any URLs
        ]
        desc_lower = description.lower()
        for prefix in prefixes:
            if desc_lower.startswith(prefix):
                description = description[len(prefix):].strip()
                desc_lower = description.lower()
                break
        
        # Capitalize
        if description and description[0].islower():
            description = description[0].upper() + description[1:]
        
        # Validate description quality - reject garbage outputs
        if not description or len(description) < 10:
            logger.error("Generated description too short or empty")
            return "Unable to generate a meaningful description of this image."
        
        # Check for URL garbage (model sometimes generates random URLs)
        if any(indicator in description.lower() for indicator in ['http', 'www.', '.com', 'youtube', 'watch?v=']):
            logger.error("⚠️ Description contains URL garbage - rejecting")
            return "A complex visual scene with multiple elements."
        
        # Detect and warn about potential hallucinations
        # These patterns indicate the model is describing concepts rather than visual content
        hallucination_patterns = [
            'is a game', 'is a puzzle', 'is a type of', 'is used for',
            'was invented', 'is made by', 'you have to', 'player has to',
            'people use', 'used to', 'can be used', 'designed to',
            'purpose is', 'function is', 'meant to be'
        ]
        
        has_hallucination = False
        for pattern in hallucination_patterns:
            if pattern in description.lower():
                has_hallucination = True
                logger.warning(f"⚠️ Hallucination pattern detected: '{pattern}'")
                break
        
        if has_hallucination:
            # Try to extract only the visual description before the hallucination
            sentences = description.split('.')
            visual_sentences = []
            for sent in sentences:
                sent_lower = sent.lower()
                if not any(pattern in sent_lower for pattern in hallucination_patterns):
                    visual_sentences.append(sent)
                else:
                    logger.info(f"Removing hallucinated sentence: '{sent}'")
                    break  # Stop at first hallucination
            
            if visual_sentences:
                description = '. '.join(s.strip() for s in visual_sentences if s.strip()).strip()
                if description and not description.endswith('.'):
                    description += '.'
                logger.info(f"Filtered to visual content: '{description}'")
            else:
                logger.warning("All sentences contained hallucinations - using generic description")
                description = "A visual scene with various elements and colors."
        
        logger.info(f"Generated description: '{description[:100]}...' ({generated_ids.shape[1]} tokens)")
        return description
        
    except Exception as e:
        logger.error(f"Error generating description: {e}")
        return "Unable to describe this image."

def answer_with_llm(description: str, question: str) -> str:
    """
    Use LLM (API or local) to generate natural language answer from image description.
    
    Args:
        description: Detailed image description from BLIP-2
        question: User's question
        
    Returns:
        Natural language answer
    """
    try:
        # Use API if available
        if Config.USE_API_LLM and llm_client:
            logger.info(f"[API LLM] Using {Config.LLM_MODEL} via {Config.LLM_PROVIDER}...")
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant answering questions about images based on their descriptions. Provide clear, concise answers based ONLY on the information given. If the description doesn't contain enough information, say so honestly."
                },
                {
                    "role": "user",
                    "content": f"Image Description: {description}\n\nQuestion: {question}\n\nProvide a clear answer based on the description above."
                }
            ]
            
            response = llm_client.chat.completions.create(
                model=Config.LLM_MODEL,
                messages=messages,
                max_tokens=150,
                temperature=0.7,
                top_p=0.9
            )
            
            answer = response.choices[0].message.content.strip()
            logger.info(f"[API LLM] Generated answer: '{answer[:100]}...'")
            return answer
        
        # Fallback to local LLM
        logger.info("[LOCAL LLM] Using TinyLlama...")
        
        prompt = f"""<|system|>
You are a helpful AI assistant answering questions about images based on their descriptions. Provide clear, concise answers based ONLY on the information given.
</s>
<|user|>
Image Description: {description}

Question: {question}
</s>
<|assistant|>"""

        inputs = llm_tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(device)
        
        with torch.no_grad():
            outputs = llm_model.generate(
                **inputs,
                max_new_tokens=100,
                min_length=5,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=llm_tokenizer.pad_token_id,
                eos_token_id=llm_tokenizer.eos_token_id
            )
        
        full_response = llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "<|assistant|>" in full_response:
            answer = full_response.split("<|assistant|>")[-1].strip()
        else:
            answer = full_response[len(prompt):].strip()
        
        answer = answer.strip()
        
        for stop in ['\n\n', '</s>', '<|', 'Question:', 'Image:']:
            if stop in answer:
                answer = answer.split(stop)[0].strip()
        
        if len(answer) < 3:
            logger.warning("LLM generated very short answer, using description")
            return description
        
        logger.info(f"[LOCAL LLM] Generated answer: '{answer[:100]}...'")
        return answer
        
    except Exception as e:
        logger.error(f"Error in LLM answering: {e}")
        return description

def answer_question_from_cache(question: str) -> str:
    """
    Answer question using pre-extracted cached features.
    Uses fast rule-based matching for common questions, with BLIP-2 fallback.
    
    Args:
        question: User's question
        
    Returns:
        Answer string
    """
    try:
        # Get cached description
        description = image_feature_cache.get('description', 'No description available')
        cached_image = image_feature_cache.get('processed_image')
        
        if not cached_image:
            return "Please upload an image first."
        
        logger.info(f"[FAST Q&A] Using cached features to answer: '{question[:50]}...'")
        
        question_lower = question.lower().strip()
        
        # FAST RULE-BASED ANSWERING for common question types
        # This avoids slow BLIP-2 inference for simple questions
        
        # 1. General "what" questions - return full description
        if any(q in question_lower for q in ['what is in', 'what do you see', 'describe', 'what does', 'what\'s in']):
            logger.info("[INSTANT] Returning cached description")
            return description
        
        # 2. Counting questions - extract numbers from description
        if any(q in question_lower for q in ['how many', 'count', 'number of']):
            import re
            # Look for numbers in description
            numbers = re.findall(r'\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b', description.lower())
            if numbers:
                num = numbers[0]
                if 'people' in question_lower or 'person' in question_lower:
                    if 'people' not in description.lower() and 'person' not in description.lower() and 'man' not in description.lower() and 'woman' not in description.lower():
                        answer = "There are no people visible in this image."
                    else:
                        answer = f"There are {num} {'person' if num == 'one' or num == '1' else 'people'} in the image."
                else:
                    # Extract what they're counting
                    obj_match = re.search(r'how many (\w+)', question_lower)
                    obj_name = obj_match.group(1) if obj_match else 'objects'
                    answer = f"There are {num} {obj_name} in the image."
                logger.info(f"[INSTANT] Count answer: {answer}")
                return answer
            else:
                # No numbers found - infer from description
                if 'people' in question_lower or 'person' in question_lower:
                    if any(word in description.lower() for word in ['people', 'person', 'man', 'woman', 'child', 'boy', 'girl']):
                        return "Based on the image, I can see people, but I cannot determine the exact count from the description."
                    else:
                        return "There are no people visible in this image."
        
        # 3. Color questions - extract colors from description
        if 'color' in question_lower or 'colour' in question_lower:
            import re
            colors = re.findall(r'\b(red|blue|green|yellow|orange|purple|pink|black|white|gray|grey|brown|gold|silver)\b', description.lower())
            if colors:
                answer = f"The main colors are {', '.join(set(colors))}."
                logger.info(f"[INSTANT] Color answer: {answer}")
                return answer
        
        # 4. Yes/No questions - analyze description
        if question_lower.startswith(('is there', 'are there', 'does', 'do', 'can you see')):
            # Extract what they're asking about
            keywords = question_lower.split()[2:5]  # Get key terms
            if any(word in description.lower() for word in keywords):
                return "Yes, based on the image description."
            else:
                return "No, I don't see that in the image."
        
        # 5. Location questions
        if any(q in question_lower for q in ['where', 'location', 'position']):
            # Extract spatial terms from description
            spatial_words = ['left', 'right', 'center', 'top', 'bottom', 'front', 'back', 'foreground', 'background']
            found_spatial = [w for w in spatial_words if w in description.lower()]
            if found_spatial:
                return f"Located in the {', '.join(found_spatial)} of the image."
        
        # FALLBACK: Use TinyLlama for complex questions (FAST & SMART!)
        logger.info("[LLM MODE] Using TinyLlama for intelligent reasoning...")
        answer = answer_with_llm(description, question)
        return answer
        
    except Exception as e:
        logger.error(f"Error answering from cache: {e}")
        return image_feature_cache.get('description', 'Unable to answer question.')

def clip_similarity(image: Image.Image, question: str) -> Tuple[float, Dict[str, torch.Tensor]]:
    """
    Calculate CLIP similarity between image and question with detailed metrics.
    
    Args:
        image: PIL Image object
        question: User's question string
        
    Returns:
        Tuple of (similarity_score, embeddings_dict)
    """
    try:
        inputs = clip_processor(
            text=[question], 
            images=image, 
            return_tensors="pt", 
            padding=True
        ).to(device)
        
        with torch.no_grad():
            # Get embeddings
            image_emb = clip_model.get_image_features(
                pixel_values=inputs['pixel_values']
            )
            text_emb = clip_model.get_text_features(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
            
            # Normalize
            image_emb_norm = image_emb / image_emb.norm(p=2, dim=-1, keepdim=True)
            text_emb_norm = text_emb / text_emb.norm(p=2, dim=-1, keepdim=True)
            
            # Similarity
            sim = (image_emb_norm @ text_emb_norm.T).squeeze().cpu().item()
        
        embeddings = {
            'image': image_emb_norm,
            'text': text_emb_norm
        }
        
        logger.info(f"CLIP similarity: {sim:.4f}")
        return sim, embeddings
        
    except Exception as e:
        logger.error(f"Error calculating CLIP similarity: {e}")
        raise


# ======================== MAIN PROCESSING FUNCTION ========================

def answer_and_explain(
    image_file: Optional[Image.Image], 
    question: Optional[str],
    enable_explanation: bool = True
) -> Tuple[str, str, str, Optional[Image.Image]]:
    """
    Main function to process VQA request with comprehensive error handling.
    
    Args:
        image_file: PIL Image from Gradio
        question: User's question text
        enable_explanation: Whether to generate Grad-CAM visualization
        
    Returns:
        Tuple of (answer, description, similarity_score, confidence_info, explanation_image)
    """
    try:
        # Input validation
        if image_file is None:
            logger.warning("No image provided")
            return "⚠️ Please provide an image.", "", "N/A", "N/A", None
        
        # Validate question
        is_valid_q, error_msg = validate_question(question)
        if not is_valid_q:
            logger.warning(f"Invalid question: {error_msg}")
            return f"⚠️ {error_msg}", "", "N/A", "N/A", None
        
        # Convert and validate image
        image = image_file.convert("RGB")
        is_valid_img, error_msg = validate_image(image)
        if not is_valid_img:
            logger.warning(f"Invalid image: {error_msg}")
            return f"⚠️ {error_msg}", "", "N/A", "N/A", None
        
        logger.info(f"Processing question: '{question[:50]}...'")
        
        # Check if features are already cached for THIS specific image
        current_image_hash = compute_image_hash(image)
        cached_hash = image_feature_cache.get('image_hash')
        cache_valid = (cached_hash is not None and cached_hash == current_image_hash)
        
        # Extract features if not cached or image changed
        if not cache_valid:
            if cached_hash is None:
                logger.info("[CACHE MISS] Extracting image features for first time...")
            else:
                logger.info("[NEW IMAGE] Image changed - extracting new features...")
            features = extract_image_features(image)
            image_feature_cache.update(features)
        else:
            logger.info("[CACHE HIT] Using pre-extracted features for fast response")
        
        # Generate answer using cached features (FAST!)
        try:
            answer = answer_question_from_cache(question)
        except Exception as e:
            logger.error(f"Answer generation failed: {e}", exc_info=True)
            return f"❌ Error generating answer: {str(e)}", "", "N/A", "N/A", None
        
        # Get cached description to show user
        cached_description = image_feature_cache.get('description', 'No description available')
        
        # Calculate CLIP similarity using cached image embeddings (FAST!)
        try:
            cached_img_emb = image_feature_cache.get('image_embeddings')
            if cached_img_emb is not None:
                # Fast similarity using cached image embeddings
                with torch.no_grad():
                    text_inputs = clip_processor(text=[question], return_tensors="pt", padding=True).to(device)
                    text_features = clip_model.get_text_features(**text_inputs)
                    text_emb_norm = text_features / text_features.norm(dim=-1, keepdim=True)
                    sim = torch.matmul(cached_img_emb, text_emb_norm.T).item()
                    sim_text = f"{sim:.4f}"
                logger.info(f"[FAST] CLIP similarity: {sim:.4f}")
            else:
                sim, embeddings = clip_similarity(image, question)
                sim_text = f"{sim:.4f}"
        except Exception as e:
            logger.error(f"CLIP similarity calculation failed: {e}", exc_info=True)
            sim = 0.0
            sim_text = "N/A"
        
        # Calculate confidence
        answer_words = answer.split() if isinstance(answer, str) else []
        conf_level, conf_desc = calculate_confidence(sim, len(answer_words))
        confidence_info = f"{conf_level}: {conf_desc}"
        
        # Generate explanation visualization
        overlay_pil = None
        if enable_explanation and Config.GRAD_CAM_ENABLED:
            try:
                logger.info("Generating Grad-CAM visualization...")
                npim = np.array(image)[:, :, ::-1].copy()  # RGB to BGR
                heatmap = grad_cam_for_clip_vit(clip_model, clip_processor, npim, question)
                
                # Overlay heatmap onto image
                overlay = cv2.addWeighted(
                    npim, 
                    Config.IMAGE_ALPHA, 
                    heatmap, 
                    Config.HEATMAP_ALPHA, 
                    0
                )
                
                # Convert back to RGB PIL
                overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                overlay_pil = Image.fromarray(overlay_rgb)
                
                logger.info("[OK] Visualization generated successfully")
                
            except Exception as e:
                logger.warning(f"Grad-CAM visualization failed: {e}")
                overlay_pil = image  # Fallback to original image
        else:
            overlay_pil = image
        
        # Format answer with emoji based on confidence
        if conf_level == "HIGH":
            answer_formatted = f"✓ {answer}"
        elif conf_level == "MEDIUM":
            answer_formatted = f"→ {answer}"
        else:
            answer_formatted = f"⚠️ {answer}"
        
        # Get cached description to show user what was extracted
        cached_description = image_feature_cache.get('description', 'No description cached')
        
        logger.info(f"Request processed successfully. Confidence: {conf_level}")
        return answer_formatted, cached_description, sim_text, confidence_info, overlay_pil
        
    except Exception as e:
        logger.error(f"Unexpected error in answer_and_explain: {e}", exc_info=True)
        return f"❌ System error: {str(e)}", "", "N/A", "N/A", None


# ======================== GRADIO INTERFACE ========================

def create_examples():
    """Create example inputs for the UI"""
    examples = [
        ["What is in this image?"],
        ["What color is the main object?"],
        ["How many people are in the image?"],
        ["What is the person doing?"],
        ["What is the weather like?"],
    ]
    return examples

# Create Gradio Interface with enhanced design
try:
    # Try to use theme (newer Gradio versions)
    demo = gr.Blocks(
        theme=gr.themes.Soft(),
        title="Visual Question Answering System"
    )
except TypeError:
    # Fallback for older Gradio versions
    demo = gr.Blocks(title="Visual Question Answering System")

with demo:
    
    gr.Markdown(
        """
        # 🔍 Visual Question Answering System
        
        ### Advanced AI-powered system for answering questions about images
        
        This system uses state-of-the-art models:
        - **BLIP-2**: For generating natural language answers
        - **CLIP**: For image-text similarity and grounding
        - **Grad-CAM**: For visual explanations (heatmap shows where the model is "looking")
        
        ---
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Input")
            image_input = gr.Image(
                type="pil", 
                label="Upload Image"
            )
            question_input = gr.Textbox(
                lines=3, 
                placeholder="Ask a question about the image (e.g., 'What is in this image?')",
                label="Your Question",
                max_lines=5
            )
            
            with gr.Row():
                run_button = gr.Button("🚀 Get Answer", variant="primary", scale=2)
                clear_button = gr.ClearButton(scale=1)
            
            enable_explanation = gr.Checkbox(
                label="Enable Visual Explanation (Grad-CAM) - Show heatmap of where the model focuses",
                value=True
            )
            
            gr.Markdown("### 💡 Example Questions")
            gr.Examples(
                examples=create_examples(),
                inputs=[question_input],
                label="Click to use"
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Results")
            
            output_answer = gr.Textbox(
                label="Answer",
                lines=3,
                elem_classes="output-box"
            )
            
            output_description = gr.Textbox(
                label="📝 Cached Image Description - What the model extracted from your image",
                lines=4,
                elem_classes="description-box"
            )
            
            with gr.Row():
                output_sim = gr.Textbox(
                    label="CLIP Similarity Score - Higher score means better image-question alignment"
                )
                output_confidence = gr.Textbox(
                    label="Confidence Level",
                    elem_classes="confidence-box"
                )
            
            output_image = gr.Image(
                label="Visual Explanation (Heatmap Overlay) - Red/yellow areas show where the model focuses attention"
            )
    
    gr.Markdown(
        """
        ---
        ### 📖 How to Use:
        1. **Upload an image** using the upload button or drag & drop
        2. **Type your question** about the image
        3. **Click "Get Answer"** to process
        4. View the **answer**, **confidence score**, and **visual explanation**
        
        ### 🎯 Tips for Best Results:
        - Use clear, specific questions
        - Ensure images are well-lit and not too small
        - Questions like "What is...", "How many...", "Where is..." work best
        
        ### ⚙️ Technical Details:
        - Model: BLIP-2 (Salesforce) + CLIP (OpenAI)
        - Device: """ + device.upper() + """
        - Explainability: Grad-CAM visualization
        """
    )
    
    # Event handlers
    run_button.click(
        fn=answer_and_explain,
        inputs=[image_input, question_input, enable_explanation],
        outputs=[output_answer, output_description, output_sim, output_confidence, output_image]
    )
    
    clear_button.add([image_input, question_input, output_answer, output_description,
                      output_sim, output_confidence, output_image])

# ======================== MAIN EXECUTION ========================

if __name__ == "__main__":
    logger.info("="*60)
    logger.info("Starting Gradio Interface")
    logger.info(f"Server will run on port {Config.SERVER_PORT}")
    logger.info("="*60)
    
    try:
        demo.launch(
            share=Config.SHARE_GRADIO,
            server_port=Config.SERVER_PORT,
            show_error=True,
            quiet=False
        )
    except Exception as e:
        logger.critical(f"Failed to launch Gradio interface: {e}", exc_info=True)
        raise
