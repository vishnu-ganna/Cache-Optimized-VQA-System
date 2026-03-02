"""
image_processing.py
Image feature extraction and description generation.
"""

import torch
import logging
import hashlib
from PIL import Image
from typing import Dict, Any
from datetime import datetime

from config import Config

logger = logging.getLogger(__name__)

# Global cache for image features
image_feature_cache = {
    'description': None,
    'image_embeddings': None,
    'processed_image': None,
    'image_hash': None,
    'timestamp': None
}


def compute_image_hash(image: Image.Image) -> str:
    """Compute a hash of the image to detect changes."""
    return hashlib.md5(image.tobytes()).hexdigest()


def extract_image_features(image: Image.Image, blip_processor, blip_model, clip_processor, clip_model, device) -> Dict[str, Any]:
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
        description = _generate_detailed_description(image, blip_processor, blip_model, device)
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
            'image_hash': compute_image_hash(image),
            'timestamp': datetime.now().isoformat()
        }


def _generate_detailed_description(image: Image.Image, blip_processor, blip_model, device) -> str:
    """
    Generate a detailed description of the image using BLIP.
    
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
                max_new_tokens=500,
                min_length=50,
                num_beams=5,
                length_penalty=1.5,
                repetition_penalty=2.0,
                no_repeat_ngram_size=3,
                temperature=0.8,
                do_sample=False,
                early_stopping=True
            )
        
        # Decode description
        description = blip_processor.decode(generated_ids[0], skip_special_tokens=True)
        description = description.strip()
        
        # Remove common caption prefixes
        prefixes_to_remove = [
            "arafed ", "there is a ", "there are ", "this is a ",
            "the image shows ", "image of ", "picture of "
        ]
        for prefix in prefixes_to_remove:
            if description.lower().startswith(prefix):
                description = description[len(prefix):]
                break
        
        # Ensure proper capitalization
        if description and description[0].islower():
            description = description[0].upper() + description[1:]
        
        # Check for URLs (hallucination indicator)
        if 'http://' in description or 'https://' in description or 'www.' in description:
            logger.warning("URL detected in description - likely hallucination!")
            sentences = description.split('.')
            description = sentences[0] + '.' if sentences else description
        
        if not description or len(description) < 10:
            logger.warning("Generated description too short, using fallback")
            return "A complex visual scene with multiple elements."
        
        # Detect and warn about potential hallucinations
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
                    break
            
            if visual_sentences:
                description = '. '.join(s.strip() for s in visual_sentences if s.strip()).strip()
                if description and not description.endswith('.'):
                    description += '.'
                logger.info(f"Filtered to visual content: '{description}'")
            else:
                logger.warning("All sentences contained hallucinations - using generic description")
                description = "A visual scene with various elements and colors."
        
        logger.info(f"Generated description: '{description[:100]}...' ({len(description)} chars)")
        return description
        
    except Exception as e:
        logger.error(f"Error generating description: {e}")
        return "Unable to describe this image."
