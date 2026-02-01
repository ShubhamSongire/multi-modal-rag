"""
Automated Evaluation Pipeline
End-to-end evaluation of RAG system
"""
import json
import time
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger

import config
from hybrid_rag import HybridRAG
from question_generation import QuestionGenerator
from evaluation_metrics import EvaluationMetrics


class EvaluationPipeline:
    """Automated evaluation pipeline for RAG system"""
    
    def __init__(self):
        """Initialize evaluation pipeline"""
        self.rag_system = None
        self.evaluator = EvaluationMetrics()
        self.questions = []
        self.results = []
        
    def load_questions(self, filepath: Path = None) -> List[Dict]:
        """
        Load evaluation questions
        
        Args:
            filepath: Path to questions file
            
        Returns:
            List of question dictionaries
        """
        if filepath is None:
            filepath = config.QUESTIONS_FILE
        
        generator = QuestionGenerator()
        self.questions = generator.load_dataset(filepath)
        
        logger.info(f"Loaded {len(self.questions)} evaluation questions")
        return self.questions
    
    def initialize_rag_system(self):
        """Initialize RAG system"""
        logger.info("Initializing RAG system for evaluation...")
        self.rag_system = HybridRAG(load_existing=True)
    
    def evaluate_all_questions(self) -> List[Dict]:
        """
        Evaluate RAG system on all questions
        
        Returns:
            List of evaluation results
        """
        if not self.rag_system:
            self.initialize_rag_system()
        
        if not self.questions:
            self.load_questions()
        
        logger.info(f"Evaluating {len(self.questions)} questions...")
        
        results = []
        
        for qa in tqdm(self.questions, desc="Evaluating questions"):
            try:
                # Run RAG system
                start_time = time.time()
                rag_result = self.rag_system.query(qa['question'])
                response_time = time.time() - start_time
                
                # Evaluate metrics
                metrics = self.evaluator.evaluate_single_query(
                    question=qa['question'],
                    generated_answer=rag_result['answer'],
                    ground_truth=qa,
                    retrieved_results=rag_result['retrieval']['rrf_results']
                )
                
                # Compile result
                result = {
                    "question_id": qa['question_id'],
                    "question": qa['question'],
                    "question_type": qa['question_type'],
                    "ground_truth_answer": qa['ground_truth_answer'],
                    "ground_truth_url": qa['ground_truth_url'],
                    "ground_truth_title": qa['ground_truth_title'],
                    "generated_answer": rag_result['answer'],
                    "retrieved_chunks": len(rag_result['retrieval']['rrf_results']),
                    "response_time": response_time,
                    **metrics
                }
                
                # Add top retrieved URL
                if rag_result['retrieval']['rrf_results']:
                    top_chunk = rag_result['retrieval']['rrf_results'][0][0]
                    result['top_retrieved_url'] = top_chunk['article_url']
                    result['top_retrieved_title'] = top_chunk['article_title']
                else:
                    result['top_retrieved_url'] = None
                    result['top_retrieved_title'] = None
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error evaluating question {qa['question_id']}: {e}")
                # Add failed result
                results.append({
                    "question_id": qa['question_id'],
                    "question": qa['question'],
                    "error": str(e),
                    "mrr_url": 0.0,
                    "ndcg@5": 0.0,
                    "semantic_similarity": 0.0
                })
        
        self.results = results
        logger.info(f"Evaluation complete: {len(results)} results")
        
        return results
    
    def calculate_aggregate_metrics(self) -> Dict:
        """
        Calculate aggregate metrics across all results
        
        Returns:
            Dictionary of aggregate metrics
        """
        if not self.results:
            logger.warning("No results to aggregate")
            return {}
        
        aggregate = self.evaluator.aggregate_metrics(self.results)
        
        # Add response time statistics
        response_times = [r.get('response_time', 0) for r in self.results if 'response_time' in r]
        if response_times:
            aggregate.update({
                "mean_response_time": sum(response_times) / len(response_times),
                "max_response_time": max(response_times),
                "min_response_time": min(response_times)
            })
        
        # Add question type breakdown
        by_type = {}
        for qtype in config.QUESTION_TYPES:
            type_results = [r for r in self.results if r.get('question_type') == qtype]
            if type_results:
                by_type[qtype] = {
                    "count": len(type_results),
                    "mean_mrr": sum(r.get('mrr_url', 0) for r in type_results) / len(type_results),
                    "mean_ndcg": sum(r.get('ndcg@5', 0) for r in type_results) / len(type_results),
                    "mean_similarity": sum(r.get('semantic_similarity', 0) for r in type_results) / len(type_results)
                }
        
        aggregate['by_question_type'] = by_type
        
        return aggregate
    
    def generate_visualizations(self, output_dir: Path = None):
        """
        Generate evaluation visualizations
        
        Args:
            output_dir: Directory to save plots
        """
        if output_dir is None:
            output_dir = config.EVALUATION_RESULTS_DIR
        
        output_dir.mkdir(exist_ok=True, parents=True)
        
        logger.info("Generating visualizations...")
        
        # Convert results to DataFrame
        df = pd.DataFrame(self.results)
        
        # 1. Metric distributions
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        metrics = ['mrr_url', 'ndcg@5', 'semantic_similarity']
        titles = ['MRR (URL-level)', 'NDCG@5', 'Semantic Similarity']
        
        for ax, metric, title in zip(axes, metrics, titles):
            if metric in df.columns:
                ax.hist(df[metric], bins=20, edgecolor='black', alpha=0.7)
                ax.set_xlabel('Score')
                ax.set_ylabel('Frequency')
                ax.set_title(f'{title} Distribution')
                ax.axvline(df[metric].mean(), color='red', linestyle='--', 
                          label=f'Mean: {df[metric].mean():.3f}')
                ax.legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / 'metric_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Metrics by question type
        if 'question_type' in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            type_metrics = df.groupby('question_type')[metrics].mean()
            type_metrics.plot(kind='bar', ax=ax)
            
            ax.set_xlabel('Question Type')
            ax.set_ylabel('Average Score')
            ax.set_title('Metrics by Question Type')
            ax.legend(['MRR', 'NDCG@5', 'Semantic Similarity'])
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            
            plt.tight_layout()
            plt.savefig(output_dir / 'metrics_by_type.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Response time distribution
        if 'response_time' in df.columns:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df['response_time'], bins=30, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Response Time (seconds)')
            ax.set_ylabel('Frequency')
            ax.set_title('Response Time Distribution')
            ax.axvline(df['response_time'].mean(), color='red', linestyle='--',
                      label=f'Mean: {df["response_time"].mean():.2f}s')
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(output_dir / 'response_times.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 4. Correlation heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        corr_metrics = ['mrr_url', 'ndcg@5', 'semantic_similarity']
        if 'response_time' in df.columns:
            corr_metrics.append('response_time')
        
        corr_df = df[corr_metrics].corr()
        sns.heatmap(corr_df, annot=True, fmt='.3f', cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Metric Correlations')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'metric_correlations.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualizations saved to {output_dir}")
    
    def save_results(self, output_dir: Path = None):
        """
        Save evaluation results
        
        Args:
            output_dir: Directory to save results
        """
        if output_dir is None:
            output_dir = config.EVALUATION_RESULTS_DIR
        
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Save detailed results as JSON
        results_file = output_dir / 'evaluation_results.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {results_file}")
        
        # Save as CSV
        csv_file = output_dir / 'evaluation_results.csv'
        df = pd.DataFrame(self.results)
        df.to_csv(csv_file, index=False)
        
        logger.info(f"CSV saved to {csv_file}")
        
        # Save aggregate metrics
        aggregate = self.calculate_aggregate_metrics()
        aggregate_file = output_dir / 'aggregate_metrics.json'
        with open(aggregate_file, 'w', encoding='utf-8') as f:
            json.dump(aggregate, f, indent=2)
        
        logger.info(f"Aggregate metrics saved to {aggregate_file}")
    
    def generate_report(self, output_dir: Path = None) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            output_dir: Directory to save report
            
        Returns:
            Report as string
        """
        if output_dir is None:
            output_dir = config.EVALUATION_RESULTS_DIR
        
        aggregate = self.calculate_aggregate_metrics()
        
        report = []
        report.append("=" * 80)
        report.append("HYBRID RAG SYSTEM - EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Overall Performance
        report.append("OVERALL PERFORMANCE SUMMARY")
        report.append("-" * 80)
        report.append(f"Total Questions Evaluated: {len(self.results)}")
        report.append("")
        report.append("Mandatory Metric:")
        report.append(f"  Mean Reciprocal Rank (URL-level): {aggregate.get('mean_mrr_url', 0):.4f} ± {aggregate.get('std_mrr_url', 0):.4f}")
        report.append(f"  Perfect MRR (rank 1): {aggregate.get('perfect_mrr_count', 0)} questions")
        report.append("")
        report.append("Custom Metrics:")
        report.append(f"  Mean NDCG@5: {aggregate.get('mean_ndcg@5', 0):.4f} ± {aggregate.get('std_ndcg@5', 0):.4f}")
        report.append(f"  Mean Semantic Similarity: {aggregate.get('mean_semantic_similarity', 0):.4f} ± {aggregate.get('std_semantic_similarity', 0):.4f}")
        report.append("")
        
        # Response Time
        if 'mean_response_time' in aggregate:
            report.append("Performance:")
            report.append(f"  Mean Response Time: {aggregate['mean_response_time']:.2f}s")
            report.append(f"  Min Response Time: {aggregate['min_response_time']:.2f}s")
            report.append(f"  Max Response Time: {aggregate['max_response_time']:.2f}s")
            report.append("")
        
        # By Question Type
        if 'by_question_type' in aggregate:
            report.append("PERFORMANCE BY QUESTION TYPE")
            report.append("-" * 80)
            for qtype, metrics in aggregate['by_question_type'].items():
                report.append(f"\n{qtype.upper()}:")
                report.append(f"  Count: {metrics['count']}")
                report.append(f"  Mean MRR: {metrics['mean_mrr']:.4f}")
                report.append(f"  Mean NDCG@5: {metrics['mean_ndcg']:.4f}")
                report.append(f"  Mean Semantic Similarity: {metrics['mean_similarity']:.4f}")
            report.append("")
        
        # Metric Justifications
        report.append("\n" + "=" * 80)
        report.append("CUSTOM METRICS JUSTIFICATION")
        report.append("=" * 80)
        report.append("")
        
        report.append("1. NDCG@5 (Normalized Discounted Cumulative Gain)")
        report.append("   Justification:")
        report.append("   - Evaluates ranking quality, not just retrieval success")
        report.append("   - Penalizes relevant documents appearing lower in results")
        report.append("   - Considers position bias: top results are more important")
        report.append("   - Standard metric in information retrieval systems")
        report.append("")
        report.append("   Calculation:")
        report.append("   - DCG@k = Σ (2^relevance - 1) / log2(position + 1)")
        report.append("   - NDCG = DCG / Ideal_DCG (normalized to [0,1])")
        report.append("")
        report.append("   Interpretation:")
        report.append("   - 1.0: Perfect ranking")
        report.append("   - 0.7-0.9: Good ranking quality")
        report.append("   - <0.4: Poor ranking")
        report.append("")
        
        report.append("2. Semantic Similarity (SBERT-based)")
        report.append("   Justification:")
        report.append("   - Measures meaning overlap beyond exact word matching")
        report.append("   - Robust to paraphrasing and different word choices")
        report.append("   - Better for LLM-generated text than n-gram metrics")
        report.append("   - Uses same embedding model as retrieval (consistency)")
        report.append("")
        report.append("   Calculation:")
        report.append("   - Cosine similarity between SBERT embeddings")
        report.append("   - cos_sim = dot(embed1, embed2) / (||embed1|| * ||embed2||)")
        report.append("")
        report.append("   Interpretation:")
        report.append("   - >0.8: Very high semantic overlap")
        report.append("   - 0.6-0.8: Good semantic match")
        report.append("   - <0.4: Low similarity or incorrect answer")
        report.append("")
        
        report_text = "\n".join(report)
        
        # Save report
        report_file = output_dir / 'evaluation_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        logger.info(f"Report saved to {report_file}")
        
        return report_text
    
    def run_full_evaluation(self):
        """Run complete evaluation pipeline"""
        logger.info("Starting full evaluation pipeline...")
        
        # Load questions
        self.load_questions()
        
        # Initialize RAG
        self.initialize_rag_system()
        
        # Evaluate
        self.evaluate_all_questions()
        
        # Generate visualizations
        self.generate_visualizations()
        
        # Save results
        self.save_results()
        
        # Generate report
        report = self.generate_report()
        
        print("\n" + report)
        
        logger.info("Evaluation pipeline complete!")


def main():
    """Main function"""
    pipeline = EvaluationPipeline()
    pipeline.run_full_evaluation()


if __name__ == "__main__":
    main()
