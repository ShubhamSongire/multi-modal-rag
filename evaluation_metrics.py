"""
Evaluation Metrics Module
Implements MRR, NDCG, and Semantic Similarity metrics
"""
import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics import ndcg_score
from sentence_transformers import SentenceTransformer, util
from loguru import logger

import config


class EvaluationMetrics:
    """Evaluation metrics for RAG system"""
    
    def __init__(self):
        """Initialize metrics calculator"""
        # Load model for semantic similarity
        self.similarity_model = SentenceTransformer(config.DENSE_MODEL_NAME)
    
    def calculate_mrr_url(
        self,
        ground_truth_url: str,
        retrieved_results: List[Tuple[Dict, float]]
    ) -> float:
        """
        Calculate Mean Reciprocal Rank at URL level
        
        Measures how quickly the system identifies the correct source document.
        For each question, find the rank position of the first correct Wikipedia URL.
        
        Args:
            ground_truth_url: Correct Wikipedia URL
            retrieved_results: List of (chunk, score) tuples
            
        Returns:
            Reciprocal rank (1/rank) or 0 if not found
        
        Interpretation:
            - 1.0: Perfect - correct URL at rank 1
            - 0.5: Correct URL at rank 2
            - 0.33: Correct URL at rank 3
            - 0.0: Correct URL not in retrieved results
        """
        for rank, (chunk, score) in enumerate(retrieved_results, start=1):
            if chunk['article_url'] == ground_truth_url:
                return 1.0 / rank
        
        return 0.0
    
    def calculate_ndcg_at_k(
        self,
        ground_truth_url: str,
        retrieved_results: List[Tuple[Dict, float]],
        k: int = 5
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain at K
        
        Measures the quality of ranking by considering both relevance and position.
        Rewards systems that rank relevant documents higher.
        
        Formula: DCG@k = Σ (2^rel_i - 1) / log2(i + 1)
                 NDCG@k = DCG@k / IDCG@k
        
        Args:
            ground_truth_url: Correct Wikipedia URL
            retrieved_results: List of (chunk, score) tuples
            k: Number of top results to consider
            
        Returns:
            NDCG score between 0 and 1
        
        Justification:
            NDCG is crucial for RAG systems because it:
            - Evaluates ranking quality, not just retrieval
            - Penalizes relevant docs appearing lower in results
            - Handles graded relevance (multiple chunks from same article)
            - Standard metric in information retrieval
        
        Interpretation:
            - 1.0: Perfect ranking - all relevant chunks at top
            - 0.7-0.9: Good ranking - relevant chunks near top
            - 0.4-0.7: Moderate - relevant chunks scattered
            - <0.4: Poor ranking quality
        """
        if not retrieved_results:
            return 0.0
        
        # Create relevance scores (binary: 1 if from correct URL, 0 otherwise)
        relevance_scores = []
        for chunk, _ in retrieved_results[:k]:
            if chunk['article_url'] == ground_truth_url:
                relevance_scores.append(1)
            else:
                relevance_scores.append(0)
        
        # If no relevant documents, return 0
        if sum(relevance_scores) == 0:
            return 0.0
        
        # Calculate DCG
        dcg = 0.0
        for i, rel in enumerate(relevance_scores, start=1):
            dcg += (2**rel - 1) / np.log2(i + 1)
        
        # Calculate Ideal DCG (all relevant docs at top)
        ideal_scores = sorted(relevance_scores, reverse=True)
        idcg = 0.0
        for i, rel in enumerate(ideal_scores, start=1):
            idcg += (2**rel - 1) / np.log2(i + 1)
        
        # Avoid division by zero
        if idcg == 0:
            return 0.0
        
        ndcg = dcg / idcg
        return float(ndcg)
    
    def calculate_semantic_similarity(
        self,
        generated_answer: str,
        ground_truth_answer: str
    ) -> float:
        """
        Calculate Semantic Similarity between generated and ground truth answers
        
        Uses sentence embeddings to measure meaning overlap beyond exact word matching.
        More robust than BLEU/ROUGE for evaluating semantic correctness.
        
        Method: Cosine similarity between SBERT embeddings
        
        Args:
            generated_answer: Answer produced by RAG system
            ground_truth_answer: Reference answer
            
        Returns:
            Similarity score between 0 and 1
        
        Justification:
            Semantic similarity is essential because:
            - Captures meaning beyond exact word matches
            - Robust to paraphrasing and word order changes
            - Better for evaluating LLM-generated text than n-gram metrics
            - Aligns with human judgment of answer quality
            - Uses same embedding model as retrieval (consistency)
        
        Interpretation:
            - >0.8: Very high semantic overlap - essentially same meaning
            - 0.6-0.8: Good semantic match - captures main ideas
            - 0.4-0.6: Moderate overlap - some related content
            - <0.4: Low similarity - different topics or incorrect
        """
        if not generated_answer or not ground_truth_answer:
            return 0.0
        
        # Encode both texts
        embeddings = self.similarity_model.encode(
            [generated_answer, ground_truth_answer],
            convert_to_tensor=True
        )
        
        # Calculate cosine similarity
        similarity = util.cos_sim(embeddings[0], embeddings[1])
        
        return float(similarity.item())
    
    def calculate_precision_at_k(
        self,
        ground_truth_url: str,
        retrieved_results: List[Tuple[Dict, float]],
        k: int = 5
    ) -> float:
        """
        Calculate Precision@K
        
        Args:
            ground_truth_url: Correct Wikipedia URL
            retrieved_results: List of (chunk, score) tuples
            k: Number of top results to consider
            
        Returns:
            Precision score
        """
        if not retrieved_results or k == 0:
            return 0.0
        
        relevant_count = sum(
            1 for chunk, _ in retrieved_results[:k]
            if chunk['article_url'] == ground_truth_url
        )
        
        return relevant_count / k
    
    def calculate_recall_at_k(
        self,
        ground_truth_url: str,
        retrieved_results: List[Tuple[Dict, float]],
        total_relevant: int,
        k: int = 5
    ) -> float:
        """
        Calculate Recall@K
        
        Args:
            ground_truth_url: Correct Wikipedia URL
            retrieved_results: List of (chunk, score) tuples
            total_relevant: Total number of relevant chunks
            k: Number of top results to consider
            
        Returns:
            Recall score
        """
        if not retrieved_results or total_relevant == 0:
            return 0.0
        
        relevant_retrieved = sum(
            1 for chunk, _ in retrieved_results[:k]
            if chunk['article_url'] == ground_truth_url
        )
        
        return relevant_retrieved / total_relevant
    
    def evaluate_single_query(
        self,
        question: str,
        generated_answer: str,
        ground_truth: Dict,
        retrieved_results: List[Tuple[Dict, float]]
    ) -> Dict:
        """
        Evaluate a single query with all metrics
        
        Args:
            question: Query question
            generated_answer: Generated answer
            ground_truth: Ground truth dictionary
            retrieved_results: Retrieved chunks
            
        Returns:
            Dictionary with all metric scores
        """
        # MRR at URL level (mandatory)
        mrr = self.calculate_mrr_url(
            ground_truth['ground_truth_url'],
            retrieved_results
        )
        
        # NDCG@5 (custom metric 1)
        ndcg = self.calculate_ndcg_at_k(
            ground_truth['ground_truth_url'],
            retrieved_results,
            k=5
        )
        
        # Semantic Similarity (custom metric 2)
        semantic_sim = self.calculate_semantic_similarity(
            generated_answer,
            ground_truth.get('ground_truth_answer', '')
        )
        
        return {
            "mrr_url": mrr,
            "ndcg@5": ndcg,
            "semantic_similarity": semantic_sim
        }
    
    def aggregate_metrics(self, results: List[Dict]) -> Dict:
        """
        Aggregate metrics across all questions
        
        Args:
            results: List of evaluation results
            
        Returns:
            Aggregated metrics
        """
        if not results:
            return {}
        
        # Calculate means
        metrics = {
            "mean_mrr_url": np.mean([r['mrr_url'] for r in results]),
            "mean_ndcg@5": np.mean([r['ndcg@5'] for r in results]),
            "mean_semantic_similarity": np.mean([r['semantic_similarity'] for r in results]),
        }
        
        # Add standard deviations
        metrics.update({
            "std_mrr_url": np.std([r['mrr_url'] for r in results]),
            "std_ndcg@5": np.std([r['ndcg@5'] for r in results]),
            "std_semantic_similarity": np.std([r['semantic_similarity'] for r in results]),
        })
        
        # Count perfect scores
        metrics.update({
            "perfect_mrr_count": sum(1 for r in results if r['mrr_url'] == 1.0),
            "perfect_ndcg_count": sum(1 for r in results if r['ndcg@5'] == 1.0),
            "high_similarity_count": sum(1 for r in results if r['semantic_similarity'] > 0.8),
        })
        
        return metrics


def main():
    """Main function for testing"""
    evaluator = EvaluationMetrics()
    
    # Test metrics
    ground_truth_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    
    # Mock retrieved results
    retrieved_results = [
        ({'article_url': "https://en.wikipedia.org/wiki/Machine_learning", 'text': 'ML text'}, 0.9),
        ({'article_url': ground_truth_url, 'text': 'AI text'}, 0.85),
        ({'article_url': "https://en.wikipedia.org/wiki/Deep_learning", 'text': 'DL text'}, 0.8),
    ]
    
    # Calculate metrics
    mrr = evaluator.calculate_mrr_url(ground_truth_url, retrieved_results)
    ndcg = evaluator.calculate_ndcg_at_k(ground_truth_url, retrieved_results, k=5)
    
    print(f"MRR (URL-level): {mrr:.4f}")
    print(f"NDCG@5: {ndcg:.4f}")
    
    # Test semantic similarity
    generated = "Artificial intelligence is the simulation of human intelligence by machines."
    reference = "AI involves creating systems that can perform tasks requiring human intelligence."
    
    sim = evaluator.calculate_semantic_similarity(generated, reference)
    print(f"Semantic Similarity: {sim:.4f}")


if __name__ == "__main__":
    main()
