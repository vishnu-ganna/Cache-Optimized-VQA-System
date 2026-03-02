"""
app.py
Main application file for Visual Question Answering System.
Orchestrates all components and provides Gradio UI.
"""

import torch
import logging
import warnings
from PIL import Image
from typing import Tuple, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import local modules
from config import Config
from models import ModelManager
from validators import validate_image, validate_question
from image_processing import image_feature_cache, compute_image_hash, extract_image_features
from llm_answering import answer_question_from_cache
from clip_utils import clip_similarity, calculate_confidence
from explain import grad_cam_for_clip_vit
from ui_components import create_examples, get_custom_css

import gradio as gr

# Suppress warnings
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


# ======================== MODEL INITIALIZATION ========================

logger.info("="*60)
logger.info("Initializing Visual Question Answering System")
logger.info("="*60)

try:
    model_manager = ModelManager(device)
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


# ======================== MAIN VQA FUNCTION ========================

def answer_and_explain(
    image_file: Optional[Image.Image], 
    question: Optional[str],
    enable_explanation: bool = True
) -> Tuple[str, str, str, str, Optional[Image.Image]]:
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
            features = extract_image_features(image, blip_processor, blip_model, clip_processor, clip_model, device)
            image_feature_cache.update(features)
        else:
            logger.info("[CACHE HIT] Using pre-extracted features for fast response")
        
        # Generate answer using cached features (FAST!)
        try:
            answer = answer_question_from_cache(question, image_feature_cache['description'], 
                                               llm_client, llm_tokenizer, llm_model, device)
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
                sim, embeddings = clip_similarity(image, question, clip_processor, clip_model, device)
                sim_text = f"{sim:.4f}"
        except Exception as e:
            logger.error(f"CLIP similarity calculation failed: {e}", exc_info=True)
            sim = 0.0
            sim_text = "N/A"
        
        # Calculate confidence
        confidence_level, confidence_desc = calculate_confidence(sim, len(answer))
        confidence_info = f"{confidence_level}: {confidence_desc}"
        
        # Generate explanation if requested
        explanation_image = None
        if enable_explanation and sim > 0:
            try:
                logger.info("Generating Grad-CAM visualization...")
                # Convert PIL Image to numpy array for Grad-CAM
                import numpy as np
                np_image = np.array(image)
                explanation_image = grad_cam_for_clip_vit(
                    clip_model,
                    clip_processor,
                    np_image, 
                    question
                )
                logger.info("[OK] Visualization generated successfully")
            except Exception as e:
                logger.error(f"Grad-CAM generation failed: {e}", exc_info=True)
                explanation_image = None
        
        logger.info(f"Request processed successfully. Confidence: {confidence_level}")
        return answer, cached_description, sim_text, confidence_info, explanation_image
        
    except Exception as e:
        logger.error(f"Unexpected error in answer_and_explain: {e}", exc_info=True)
        return f"❌ An unexpected error occurred: {str(e)}", "", "N/A", "N/A", None


# ======================== GRADIO UI ========================

def create_interface():
    """Create and configure the Gradio interface"""
    
    with gr.Blocks(title="Visual Question Answering System") as demo:
        gr.HTML(f"<style>{get_custom_css()}</style>")
        
        gr.Markdown(
            """
            # 🔍 Visual Question Answering System
            ### Powered by BLIP, CLIP, and Llama 3.3 70B
            
            Upload an image and ask questions about it. The system will:
            - Extract detailed visual features (cached for speed)
            - Answer using intelligent LLM reasoning
            - Provide confidence scores and visual explanations
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Input")
                
                image_input = gr.Image(
                    label="Upload Image",
                    type="pil",
                    elem_classes="image-input"
                )
                
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="What do you want to know about this image?",
                    lines=2
                )
                
                with gr.Row():
                    run_button = gr.Button("🚀 Get Answer", variant="primary", scale=2)
                    clear_button = gr.ClearButton(scale=1)
                
                enable_explanation = gr.Checkbox(
                    label="Enable Visual Explanation (Grad-CAM)",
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
                    label="📝 Cached Image Description",
                    lines=4,
                    elem_classes="description-box"
                )
                
                with gr.Row():
                    output_sim = gr.Textbox(
                        label="CLIP Similarity Score"
                    )
                    output_confidence = gr.Textbox(
                        label="Confidence Level",
                        elem_classes="confidence-box"
                    )
                
                output_image = gr.Image(
                    label="Visual Explanation (Heatmap)"
                )
        
        gr.Markdown(
            f"""
            ---
            ### 📖 How to Use:
            1. **Upload an image** - Features are extracted once and cached
            2. **Type your question** about the image
            3. **Click "Get Answer"** to process
            4. View the **answer**, **confidence**, and **visual explanation**
            
            ### ⚙️ Technical Details:
            - Vision Model: BLIP (Salesforce)
            - Similarity: CLIP (OpenAI)
            - Reasoning: Llama 3.3 70B via Groq API
            - Device: {device.upper()}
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
    
    return demo


# ======================== MAIN ENTRY POINT ========================

if __name__ == "__main__":
    logger.info("="*60)
    logger.info("Starting Gradio Interface")
    logger.info("="*60)
    
    demo = create_interface()
    demo.launch(
        share=Config.SHARE_GRADIO,
        server_name="0.0.0.0",
        server_port=7860
    )
