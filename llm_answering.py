"""
llm_answering.py
LLM-based question answering from image descriptions.
"""

import torch
import logging
from config import Config

logger = logging.getLogger(__name__)


def answer_with_llm(description: str, question: str, llm_client, llm_tokenizer, llm_model, device) -> str:
    """
    Use LLM (API or local) to generate natural language answer from image description.
    
    Args:
        description: Detailed image description from BLIP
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
            answer = full_response.strip()
        
        # Clean up
        if not answer or len(answer) < 3:
            answer = "I cannot provide a clear answer based on the image description."
        
        logger.info(f"[LOCAL LLM] Generated answer: '{answer[:100]}...'")
        return answer
        
    except Exception as e:
        logger.error(f"Error generating LLM answer: {e}")
        return f"Error: Unable to generate answer. {str(e)}"


def answer_question_from_cache(question: str, cached_description: str, llm_client, llm_tokenizer, llm_model, device) -> str:
    """
    Answer question using cached image description.
    Uses rule-based answering for simple questions, LLM for complex ones.
    
    Args:
        question: User's question
        cached_description: Pre-computed image description
        
    Returns:
        Answer string
    """
    q_lower = question.lower().strip()
    
    # Rule-based fast answering for simple questions
    if any(word in q_lower for word in ['what color', 'what colour']):
        # Extract color information from description
        colors = ['red', 'blue', 'green', 'yellow', 'black', 'white', 'orange', 
                 'purple', 'pink', 'brown', 'gray', 'grey', 'silver', 'gold']
        found_colors = [c for c in colors if c in cached_description.lower()]
        if found_colors:
            return f"The image contains {', '.join(found_colors)} colors."
    
    if q_lower.startswith('how many'):
        # Try to extract count from description
        import re
        numbers = re.findall(r'\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b', 
                            cached_description.lower())
        if numbers:
            return f"Based on the description, there appear to be {numbers[0]} items mentioned."
    
    # For complex questions, use LLM
    logger.info("[CACHED] Using LLM to answer from cached description")
    return answer_with_llm(cached_description, question, llm_client, llm_tokenizer, llm_model, device)
