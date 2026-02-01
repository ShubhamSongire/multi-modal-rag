"""
Main Pipeline Script
Complete end-to-end pipeline for building and indexing the RAG system
"""
import argparse
from pathlib import Path
from loguru import logger
import sys

import config
# Use lazy imports to avoid loading heavy dependencies when not needed


def setup_logging():
    """Setup logging configuration"""
    logger.remove()  # Remove default handler
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level=config.LOG_LEVEL
    )
    logger.add(
        config.LOG_FILE,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function} - {message}",
        level=config.LOG_LEVEL,
        rotation="10 MB"
    )


def collect_data(use_existing_fixed=True):
    """
    Step 1: Collect Wikipedia articles
    
    Args:
        use_existing_fixed: Use existing fixed URLs if available
    """
    logger.info("=" * 80)
    logger.info("STEP 1: Data Collection")
    logger.info("=" * 80)
    
    from data_collection import WikipediaDataCollector
    
    collector = WikipediaDataCollector()
    corpus = collector.collect_corpus(use_existing_fixed=use_existing_fixed)
    
    logger.info(f"✓ Collected {len(corpus)} Wikipedia articles")
    return corpus


def preprocess_data(corpus=None):
    """
    Step 2: Preprocess and chunk articles
    
    Args:
        corpus: List of article dictionaries (if None, loads from file)
    """
    logger.info("=" * 80)
    logger.info("STEP 2: Preprocessing and Chunking")
    logger.info("=" * 80)
    
    from preprocessing import TextPreprocessor
    
    preprocessor = TextPreprocessor()
    
    if corpus is None:
        # Load from file
        import json
        corpus_path = config.DATA_DIR / "raw_corpus.json"
        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus = json.load(f)
    
    chunks = preprocessor.process_corpus(corpus)
    
    logger.info(f"✓ Created {len(chunks)} chunks")
    return chunks


def build_indices(chunks=None):
    """
    Step 3: Build retrieval indices
    
    Args:
        chunks: List of chunk dictionaries (if None, loads from file)
    """
    logger.info("=" * 80)
    logger.info("STEP 3: Building Retrieval Indices")
    logger.info("=" * 80)
    
    from preprocessing import TextPreprocessor
    from hybrid_rag import HybridRAG
    
    if chunks is None:
        preprocessor = TextPreprocessor()
        chunks = preprocessor.load_processed_chunks()
    
    rag = HybridRAG(load_existing=False)
    rag.build_indices(chunks)
    
    logger.info("✓ Indices built and saved")
    return rag


def generate_questions():
    """
    Step 4: Generate evaluation questions
    """
    logger.info("=" * 80)
    logger.info("STEP 4: Question Generation")
    logger.info("=" * 80)
    
    from question_generation import QuestionGenerator
    
    generator = QuestionGenerator()
    questions = generator.generate_dataset(config.NUM_QUESTIONS)
    generator.save_dataset()
    
    logger.info(f"✓ Generated {len(questions)} evaluation questions")
    return questions


def run_evaluation():
    """
    Step 5: Run evaluation pipeline
    """
    logger.info("=" * 80)
    logger.info("STEP 5: Evaluation")
    logger.info("=" * 80)
    
    from evaluation_pipeline import EvaluationPipeline
    
    pipeline = EvaluationPipeline()
    pipeline.run_full_evaluation()
    
    logger.info("✓ Evaluation complete")


def main():
    """Main pipeline execution"""
    parser = argparse.ArgumentParser(description="Hybrid RAG System Pipeline")
    
    parser.add_argument(
        '--step',
        type=str,
        choices=['all', 'collect', 'preprocess', 'index', 'questions', 'evaluate'],
        default='all',
        help='Pipeline step to execute'
    )
    
    parser.add_argument(
        '--use-existing-fixed',
        action='store_true',
        default=True,
        help='Use existing fixed URLs'
    )
    
    parser.add_argument(
        '--generate-new-fixed',
        action='store_true',
        help='Generate new fixed URLs (ignores existing)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    
    logger.info("=" * 80)
    logger.info("HYBRID RAG SYSTEM - PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Executing: {args.step}")
    logger.info("")
    
    try:
        if args.step == 'all':
            # Run complete pipeline
            use_existing = not args.generate_new_fixed
            
            corpus = collect_data(use_existing_fixed=use_existing)
            chunks = preprocess_data(corpus)
            build_indices(chunks)
            generate_questions()
            run_evaluation()
            
            logger.success("✓ Complete pipeline executed successfully!")
            
        elif args.step == 'collect':
            use_existing = not args.generate_new_fixed
            collect_data(use_existing_fixed=use_existing)
            
        elif args.step == 'preprocess':
            preprocess_data()
            
        elif args.step == 'index':
            build_indices()
            
        elif args.step == 'questions':
            generate_questions()
            
        elif args.step == 'evaluate':
            run_evaluation()
        
        logger.success(f"✓ Step '{args.step}' completed successfully!")
        
    except Exception as e:
        logger.error(f"✗ Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
