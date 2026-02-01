"""
Configuration file for Hybrid RAG System
"""
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CACHE_DIR = BASE_DIR / "cache"

# Create directories
for dir_path in [DATA_DIR, MODELS_DIR, RESULTS_DIR, CACHE_DIR]:
    dir_path.mkdir(exist_ok=True)

# Dataset Configuration
FIXED_URLS_COUNT = 200
RANDOM_URLS_COUNT = 300
TOTAL_URLS_COUNT = FIXED_URLS_COUNT + RANDOM_URLS_COUNT
MIN_WORDS_PER_PAGE = 200

# Fixed URLs file path
FIXED_URLS_FILE = DATA_DIR / "fixed_urls.json"

# Chunking Configuration
CHUNK_SIZE = 300  # tokens (200-400 range, using middle)
CHUNK_OVERLAP = 50  # tokens
MAX_CHUNK_SIZE = 400
MIN_CHUNK_SIZE = 200

# Dense Retrieval Configuration
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # Fast and efficient
# Alternative: "sentence-transformers/all-mpnet-base-v2"  # Higher quality
DENSE_TOP_K = 10
VECTOR_DB_PATH = DATA_DIR / "vector_db"

# Sparse Retrieval Configuration
SPARSE_TOP_K = 10
BM25_INDEX_PATH = DATA_DIR / "bm25_index.pkl"

# RRF Configuration
RRF_K = 60  # Standard RRF constant
RRF_TOP_N = 5  # Final number of chunks for context

# LLM Configuration
LLM_MODEL_NAME = "google/flan-t5-base"  # Good balance of quality and speed
# Alternatives:
# - "distilgpt2" (faster, less quality)
# - "meta-llama/Llama-2-7b-chat-hf" (requires authentication, better quality)
MAX_NEW_TOKENS = 512
LLM_TEMPERATURE = 0.3
MAX_CONTEXT_LENGTH = 2048

# Question Generation Configuration
NUM_QUESTIONS = 100
QUESTIONS_FILE = DATA_DIR / "questions_dataset.json"
QUESTION_TYPES = ["factual", "comparative", "inferential", "multi-hop"]

# Evaluation Configuration
EVALUATION_RESULTS_DIR = RESULTS_DIR / "evaluation"
EVALUATION_RESULTS_DIR.mkdir(exist_ok=True)

# Metrics Configuration
METRICS = {
    "mandatory": ["mrr_url"],
    "custom": ["ndcg@5", "semantic_similarity"]  # Can be changed
}

# UI Configuration
UI_TITLE = "Hybrid RAG System"
UI_PORT = 8501

# Logging Configuration
LOG_LEVEL = "DEBUG"
LOG_FILE = BASE_DIR / "rag_system.log"

# Performance Configuration
BATCH_SIZE = 32
USE_GPU = True  # Set to False if no GPU available

# Wikipedia Scraping Configuration
WIKIPEDIA_LANGUAGE = "en"
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
