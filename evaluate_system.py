"""
evaluate_system.py

Comprehensive evaluation script for VQA system.
Tests on sample questions and generates performance metrics.
"""

import json
import time
import numpy as np
from pathlib import Path
from PIL import Image
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import your system modules
from models import ModelManager
from image_processing import extract_image_features
from llm_answering import answer_question_from_cache
from clip_utils import clip_similarity, calculate_confidence
from validators import validate_image, validate_question
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VQAEvaluator:
    """Evaluator for VQA system performance"""
    
    def __init__(self):
        logger.info("Loading models for evaluation...")
        import torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        self.model_manager = ModelManager(self.device)
        self.models = self.model_manager.get_models()
        self.cache = {}
        
    def evaluate_single(self, image_path, question, ground_truth):
        """Evaluate a single image-question pair"""
        try:
            # Load and validate image
            image = Image.open(image_path).convert("RGB")
            validate_image(image)
            
            # Validate question
            validate_question(question)
            
            # Extract features
            start_time = time.time()
            features = extract_image_features(
                image,
                self.models['blip_processor'],
                self.models['blip_model'],
                self.models['clip_processor'],
                self.models['clip_model'],
                self.device
            )
            feature_time = time.time() - start_time
            
            # Generate answer
            start_time = time.time()
            answer = answer_question_from_cache(
                question,
                features['description'],
                self.models['llm_client'],
                self.models['llm_tokenizer'],
                self.models['llm_model'],
                self.device
            )
            answer_time = time.time() - start_time
            
            # Calculate similarity and confidence
            img = features.get('processed_image')
            if img:
                similarity, _ = clip_similarity(
                    img,
                    question,
                    self.models['clip_processor'],
                    self.models['clip_model'],
                    self.device
                )
            else:
                similarity = 0.0
            
            confidence_level, confidence_desc = calculate_confidence(
                similarity,
                len(answer)
            )
            
            # Check correctness (simple string matching for now)
            correct = self._check_answer(answer, ground_truth)
            
            return {
                'question': question,
                'answer': answer,
                'ground_truth': ground_truth,
                'correct': correct,
                'similarity': similarity,
                'confidence': confidence_level,
                'feature_time': feature_time,
                'answer_time': answer_time,
                'total_time': feature_time + answer_time
            }
            
        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            return None
    
    def _check_answer(self, answer, ground_truth):
        """Check if answer matches ground truth"""
        answer = answer.lower().strip()
        
        # Handle multiple ground truth answers
        if isinstance(ground_truth, list):
            ground_truths = [gt.lower().strip() for gt in ground_truth]
        else:
            ground_truths = [ground_truth.lower().strip()]
        
        # Check for exact match or substring match
        for gt in ground_truths:
            if gt in answer or answer in gt:
                return True
        return False
    
    def evaluate_dataset(self, test_cases):
        """Evaluate on a list of test cases"""
        results = []
        correct_count = 0
        
        for i, case in enumerate(test_cases):
            logger.info(f"Evaluating case {i+1}/{len(test_cases)}")
            
            result = self.evaluate_single(
                case['image'],
                case['question'],
                case['answer']
            )
            
            if result:
                results.append(result)
                if result['correct']:
                    correct_count += 1
        
        # Calculate metrics
        accuracy = correct_count / len(results) if results else 0
        avg_similarity = np.mean([r['similarity'] for r in results])
        avg_time_first = results[0]['total_time'] if results else 0
        avg_time_cached = np.mean([r['total_time'] for r in results[1:]]) if len(results) > 1 else 0
        
        # Confidence calibration
        confidence_accuracy = self._calculate_confidence_calibration(results)
        
        metrics = {
            'total_questions': len(results),
            'correct': correct_count,
            'accuracy': accuracy,
            'avg_similarity': avg_similarity,
            'avg_time_first_query': avg_time_first,
            'avg_time_cached': avg_time_cached,
            'confidence_calibration': confidence_accuracy
        }
        
        return results, metrics
    
    def _calculate_confidence_calibration(self, results):
        """Calculate accuracy by confidence level"""
        by_confidence = {'HIGH': [], 'MEDIUM': [], 'LOW': []}
        
        for r in results:
            by_confidence[r['confidence']].append(r['correct'])
        
        calibration = {}
        for level, corrects in by_confidence.items():
            if corrects:
                calibration[level] = {
                    'count': len(corrects),
                    'accuracy': sum(corrects) / len(corrects),
                    'percentage': len(corrects) / len(results) * 100
                }
        
        return calibration


def create_sample_test_cases():
    """Create sample test cases for evaluation"""
    import json
    from pathlib import Path
    
    # Try to load from JSON file first
    test_file = Path('test_cases.json')
    if test_file.exists():
        logger.info(f"Loading test cases from {test_file}")
        with open(test_file, 'r') as f:
            return json.load(f)
    
    # Fallback to built-in test cases
    logger.warning("test_cases.json not found, using minimal test set")
    test_cases = [
        {
            'image': 'Test_Images/avatarr.jpg',
            'question': 'What is the person doing?',
            'answer': ['standing', 'leaning', 'posing']
        }
    ]
    return test_cases


def main():
    """Run evaluation"""
    logger.info("=" * 60)
    logger.info("Starting VQA System Evaluation")
    logger.info("=" * 60)
    
    # Initialize evaluator
    evaluator = VQAEvaluator()
    
    # Load test cases
    test_cases = create_sample_test_cases()
    logger.info(f"Loaded {len(test_cases)} test cases")
    
    # Run evaluation
    results, metrics = evaluator.evaluate_dataset(test_cases)
    
    # Print results
    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Total Questions: {metrics['total_questions']}")
    logger.info(f"Correct Answers: {metrics['correct']}")
    logger.info(f"Accuracy: {metrics['accuracy']:.2%}")
    logger.info(f"Average Similarity: {metrics['avg_similarity']:.4f}")
    logger.info(f"First Query Time: {metrics['avg_time_first_query']:.2f}s")
    logger.info(f"Cached Query Time: {metrics['avg_time_cached']:.2f}s")
    
    logger.info("\nConfidence Calibration:")
    for level, stats in metrics['confidence_calibration'].items():
        logger.info(f"  {level}: {stats['accuracy']:.2%} accuracy "
                   f"({stats['count']} questions, {stats['percentage']:.1f}%)")
    
    # Save results
    output_path = Path('evaluation_results.json')
    with open(output_path, 'w') as f:
        json.dump({
            'metrics': metrics,
            'detailed_results': results
        }, f, indent=2)
    
    logger.info(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
