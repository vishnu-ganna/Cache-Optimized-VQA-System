"""
clip_utils.py
CLIP similarity scoring and confidence calculation.
"""

import torch
import logging
from typing import Tuple
from PIL import Image

logger = logging.getLogger(__name__)


def clip_similarity(image: Image.Image, text: str, clip_processor, clip_model, device) -> Tuple[float, dict]:
    """
    Calculate CLIP similarity score between image and text.
    
    Args:
        image: PIL Image
        text: Text query
        
    Returns:
        Tuple of (similarity_score, embeddings_dict)
    """
    try:
        with torch.no_grad():
            # Process image and text
            inputs = clip_processor(
                text=[text], 
                images=image, 
                return_tensors="pt", 
                padding=True
            ).to(device)
            
            # Get features
            outputs = clip_model(**inputs)
            image_embeds = outputs.image_embeds
            text_embeds = outputs.text_embeds
            
            # Normalize embeddings
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
            
            # Calculate cosine similarity
            similarity = torch.matmul(image_embeds, text_embeds.T).item()
            
            embeddings = {
                'image_embeds': image_embeds,
                'text_embeds': text_embeds
            }
            
            return similarity, embeddings
            
    except Exception as e:
        logger.error(f"Error calculating CLIP similarity: {e}")
        return 0.0, {}


def calculate_confidence(similarity_score: float, answer_length: int) -> Tuple[str, str]:
    """
    Calculate confidence level based on similarity score and answer characteristics.
    
    Args:
        similarity_score: CLIP similarity score
        answer_length: Length of generated answer
        
    Returns:
        Tuple of (confidence_level, description)
    """
    # Confidence thresholds
    if similarity_score >= 0.30:
        level = "HIGH"
        desc = "The model is confident about this answer"
    elif similarity_score >= 0.20:
        level = "MEDIUM"
        desc = "The model has moderate confidence about this answer"
    else:
        level = "LOW"
        desc = "The model has low confidence. Consider rephrasing your question"
    
    # Adjust based on answer length
    if answer_length < 3:
        desc += ". (Very short answer may indicate uncertainty)"
    
    return level, desc
