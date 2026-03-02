"""
explain.py

Advanced Grad-CAM-style explainability module for CLIP ViT models.
Provides visual explanations showing which regions of the image the model
focuses on when answering questions.

This implementation:
- Uses gradient-based attention visualization (Grad-CAM)
- Hooks into CLIP's Vision Transformer architecture
- Generates heatmaps showing model attention
- Supports multiple visualization modes

Author: Visual AI Research Team
Date: November 2025
"""

import torch
import numpy as np
import cv2
from PIL import Image
import logging
from typing import Optional, Tuple
import torchvision.transforms as T
from transformers import CLIPProcessor

# Setup logging
logger = logging.getLogger(__name__)

# ======================== HELPER FUNCTIONS ========================

def preprocess_for_clip_np(np_image: np.ndarray) -> Image.Image:
    """
    Convert numpy BGR image to PIL RGB image for CLIP processing.
    
    Args:
        np_image: Numpy array in BGR format (OpenCV convention)
        
    Returns:
        PIL Image in RGB format
    """
    try:
        pil = Image.fromarray(cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB))
        return pil
    except Exception as e:
        logger.error(f"Error in image preprocessing: {e}")
        raise

def heatmap_to_bgr(heatmap: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """
    Convert normalized heatmap to colored BGR heatmap.
    
    Args:
        heatmap: 2D array normalized to [0, 1]
        size: Target size as (height, width)
        
    Returns:
        Colored BGR heatmap
    """
    try:
        # Ensure heatmap is in valid range
        heatmap = np.clip(heatmap, 0, 1)
        
        # Apply colormap (JET: blue=low, red=high)
        colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        
        # Resize to target size
        resized = cv2.resize(colored, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
        
        return resized
    except Exception as e:
        logger.error(f"Error creating colored heatmap: {e}")
        raise

def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """
    Normalize heatmap to [0, 1] range.
    
    Args:
        heatmap: Raw heatmap array
        
    Returns:
        Normalized heatmap
    """
    heatmap = heatmap - heatmap.min()
    max_val = heatmap.max()
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap


# ======================== MAIN GRAD-CAM FUNCTION ========================

def grad_cam_for_clip_vit(
    clip_model, 
    clip_processor, 
    np_image_bgr: np.ndarray, 
    question: str
) -> np.ndarray:
    """
    Generate Grad-CAM visualization for CLIP Vision Transformer.
    
    This function:
    1. Processes the image and text through CLIP
    2. Hooks into the last transformer layer to capture activations
    3. Computes gradients via backpropagation
    4. Generates a heatmap showing spatial attention
    5. Returns colored heatmap overlay
    
    Args:
        clip_model: Pretrained CLIP model
        clip_processor: CLIP processor for input preprocessing
        np_image_bgr: Input image as numpy array (BGR format)
        question: Text query
        
    Returns:
        Colored BGR heatmap of the same size as input image
    """
    try:
        device = next(clip_model.parameters()).device
        
        # Preprocess image
        pil = preprocess_for_clip_np(np_image_bgr)
        inputs = clip_processor(
            text=[question], 
            images=pil, 
            return_tensors="pt"
        ).to(device)
        
        # Access the vision transformer encoder
        image_model = clip_model.vision_model
        
        # Storage for hooks
        activations = {}
        grads = {}
        
        def forward_hook(module, inp, out):
            """Capture forward pass activations"""
            # Handle both tensor and tuple returns
            if isinstance(out, tuple):
                activations['value'] = out[0].detach()
            else:
                activations['value'] = out.detach()
        
        def backward_hook(module, grad_in, grad_out):
            """Capture backward pass gradients"""
            # Handle gradient returns safely
            if isinstance(grad_out, tuple) and len(grad_out) > 0:
                if grad_out[0] is not None:
                    grads['value'] = grad_out[0].detach()
            elif grad_out is not None:
                grads['value'] = grad_out.detach()
        
        # Register hooks on the last transformer layer
        try:
            # Try to hook the output layer of the last encoder block
            target_module = image_model.encoder.layers[-1]
            logger.debug(f"Hooking into layer: {target_module.__class__.__name__}")
        except Exception as e:
            logger.warning(f"Could not access last encoder layer: {e}")
            # Fallback to blended uniform heatmap
            h, w = np_image_bgr.shape[:2]
            fallback_heatmap = cv2.applyColorMap(
                np.uint8(128 * np.ones((h, w))), 
                cv2.COLORMAP_JET
            )
            return cv2.addWeighted(np_image_bgr, 0.6, fallback_heatmap, 0.4, 0)
        
        fh = target_module.register_forward_hook(forward_hook)
        bh = target_module.register_full_backward_hook(backward_hook)
        
        # Forward pass through vision model
        try:
            image_outputs = image_model(
                pixel_values=inputs['pixel_values']
            )
        except TypeError:
            # Fallback for different API versions
            image_outputs = image_model(inputs['pixel_values'])
        
        # Get image features (after projection)
        image_features = clip_model.visual_projection(image_outputs.pooler_output)
        
        # Get text features
        try:
            text_outputs = clip_model.text_model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
        except TypeError:
            # Fallback for different API versions
            text_outputs = clip_model.text_model(
                inputs['input_ids'],
                inputs['attention_mask']
            )
        
        # Handle both dict and object returns
        if hasattr(text_outputs, 'pooler_output'):
            text_features = clip_model.text_projection(text_outputs.pooler_output)
        else:
            text_features = clip_model.text_projection(text_outputs[1])
        
        # Compute normalized similarity
        image_emb = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        text_emb = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        sim = (image_emb * text_emb).sum()
        
        # Backpropagate to get gradients
        clip_model.zero_grad()
        sim.backward(retain_graph=False)
        
        # Retrieve activations and gradients
        act = activations.get('value')  # Shape: (B, seq_len, hidden_dim)
        g = grads.get('value')          # Shape: (B, seq_len, hidden_dim)
        
        if act is None or g is None:
            logger.warning("Failed to capture activations or gradients")
            h, w = np_image_bgr.shape[:2]
            fallback_heatmap = cv2.applyColorMap(
                np.uint8(128 * np.ones((h, w))), 
                cv2.COLORMAP_JET
            )
            return cv2.addWeighted(np_image_bgr, 0.6, fallback_heatmap, 0.4, 0)
        
        # Compute Grad-CAM
        # Global average pooling of gradients along hidden dimension
        weights = g.mean(dim=-1).squeeze(0)  # Shape: (seq_len,)
        
        # Remove CLS token (first token)
        patch_acts = act.squeeze(0)[1:, :].cpu().numpy()  # (num_patches, hidden_dim)
        patch_weights = weights[1:].cpu().numpy()           # (num_patches,)
        
        # Weighted combination of activations
        # Each patch's importance = sum of (activation * weight) across hidden dims
        cam = np.zeros(patch_acts.shape[0])
        for i in range(patch_acts.shape[0]):
            cam[i] = np.dot(patch_acts[i], g.squeeze(0)[i+1, :].cpu().numpy())
        
        # Apply ReLU (only positive contributions)
        cam = np.maximum(cam, 0)
        
        # Normalize
        cam = normalize_heatmap(cam)
        
        # Reshape to spatial grid
        num_patches = cam.shape[0]
        grid_size = int(np.sqrt(num_patches))
        
        if grid_size * grid_size == num_patches:
            cam_2d = cam.reshape(grid_size, grid_size)
        else:
            # Handle non-square patch grids
            grid_h = int(np.ceil(np.sqrt(num_patches)))
            grid_w = int(np.ceil(num_patches / grid_h))
            cam_padded = np.pad(cam, (0, grid_h * grid_w - num_patches), mode='constant')
            cam_2d = cam_padded.reshape(grid_h, grid_w)
        
        # Upsample to image resolution
        h, w = np_image_bgr.shape[:2]
        cam_resized = cv2.resize(
            cam_2d, 
            (w, h), 
            interpolation=cv2.INTER_CUBIC
        )
        
        # Final normalization
        cam_resized = normalize_heatmap(cam_resized)
        
        # Convert to colored heatmap
        heatmap_bgr = heatmap_to_bgr(cam_resized, (h, w))
        
        # Blend heatmap with original image (50% heatmap, 50% original)
        blended = cv2.addWeighted(np_image_bgr, 0.5, heatmap_bgr, 0.5, 0)
        
        # Clean up hooks
        fh.remove()
        bh.remove()
        
        logger.debug(f"Grad-CAM heatmap generated: {blended.shape}")
        return blended
        
    except Exception as e:
        logger.error(f"Error in Grad-CAM generation: {e}", exc_info=True)
        # Return fallback blended with original image
        h, w = np_image_bgr.shape[:2]
        fallback_heatmap = cv2.applyColorMap(
            np.uint8(128 * np.ones((h, w))), 
            cv2.COLORMAP_JET
        )
        return cv2.addWeighted(np_image_bgr, 0.6, fallback_heatmap, 0.4, 0)
