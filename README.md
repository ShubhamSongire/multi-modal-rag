# Hybrid RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system combining **dense vector retrieval**, **sparse keyword retrieval (BM25)**, and **Reciprocal Rank Fusion (RRF)** to answer questions from 500 Wikipedia articles.

## 🎯 Features

- **Hybrid Retrieval**: Combines semantic (dense) and keyword (sparse) search
- **Dense Retrieval**: Sentence transformers for semantic similarity
- **Sparse Retrieval**: BM25 algorithm for keyword matching
- **RRF Fusion**: Intelligent combination of retrieval methods
- **LLM Generation**: Flan-T5 for answer generation
- **Automated Evaluation**: 100 generated questions with comprehensive metrics
- **Interactive UI**: Streamlit web interface
- **Comprehensive Metrics**: MRR, NDCG@5, Semantic Similarity

## 📋 Requirements

- Python 3.8+
- 8GB+ RAM (16GB recommended for better performance)
- GPU (optional, but recommended for faster LLM inference)

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd RAG

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"
```

### 2. Build the System

Run the complete pipeline to collect data, build indices, and generate questions:

```bash
# Complete pipeline (this will take some time)
python main.py --step all

# Or run steps individually:
python main.py --step collect       # Collect Wikipedia articles
python main.py --step preprocess    # Preprocess and chunk text
python main.py --step index         # Build retrieval indices
python main.py --step questions     # Generate evaluation questions
python main.py --step evaluate      # Run evaluation
```

**Note**: The first run will:
- Collect 200 fixed + 300 random Wikipedia URLs (500 total)
- Download and preprocess articles
- Build FAISS and BM25 indices
- Generate 100 evaluation questions
- This may take 30-60 minutes depending on your internet speed and hardware

### 3. Launch the UI

```bash
# Start Streamlit app
streamlit run app.py

# Or specify port:
streamlit run app.py --server.port 8501
```

The UI will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
RAG/
├── config.py                    # Configuration settings
├── main.py                      # Main pipeline script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
├── data_collection.py          # Wikipedia data collection
├── preprocessing.py            # Text preprocessing and chunking
├── dense_retrieval.py          # Dense vector retrieval (FAISS)
├── sparse_retrieval.py         # Sparse retrieval (BM25)
├── hybrid_rag.py               # Hybrid RAG system
├── question_generation.py      # Question generation
├── evaluation_metrics.py       # Evaluation metrics
├── evaluation_pipeline.py      # Automated evaluation
├── app.py                      # Streamlit UI
│
├── data/                       # Data directory
│   ├── fixed_urls.json         # 200 fixed Wikipedia URLs
│   ├── raw_corpus.json         # Downloaded articles
│   ├── processed_chunks.json   # Preprocessed chunks
│   ├── questions_dataset.json  # Evaluation questions
│   ├── vector_db/              # FAISS index
│   └── bm25_index.pkl          # BM25 index
│
└── results/                    # Evaluation results
    └── evaluation/
        ├── evaluation_results.json
        ├── evaluation_results.csv
        ├── aggregate_metrics.json
        ├── evaluation_report.txt
        └── *.png (visualizations)
```

## 🎮 Usage Examples

### Using the Web UI

1. Launch the app: `streamlit run app.py`
2. Enter your question in the text area
3. Click "Search" to get answers
4. View:
   - Generated answer
   - Retrieved chunks from all methods (Dense, Sparse, RRF)
   - Performance metrics and timing
   - Source articles with links

### Using Python API

```python
from hybrid_rag import HybridRAG

# Initialize RAG system
rag = HybridRAG(load_existing=True)

# Query the system
result = rag.query("What is artificial intelligence?")

# Access results
print("Answer:", result['answer'])
print("Sources:", [chunk['article_title'] for chunk, _ in result['retrieval']['rrf_results']])
print("Time:", result['total_time'])
```

### Running Evaluation

```bash
# Run complete evaluation pipeline
python evaluation_pipeline.py

# Or using main script
python main.py --step evaluate
```

Results will be saved in `results/evaluation/`:
- `evaluation_results.json` - Detailed results for each question
- `evaluation_results.csv` - CSV format for analysis
- `aggregate_metrics.json` - Summary statistics
- `evaluation_report.txt` - Comprehensive text report
- Visualization plots (PNG files)

## 📊 Evaluation Metrics

### Mandatory Metric

**1. Mean Reciprocal Rank (MRR) - URL Level**
- Measures how quickly the system finds the correct source document
- Calculation: `MRR = (1/N) × Σ(1/rank_i)` where rank_i is position of first correct URL
- Interpretation:
  - 1.0 = Perfect (correct URL at rank 1)
  - 0.5 = Correct URL at rank 2
  - 0.0 = Correct URL not in results

### Custom Metrics

**2. NDCG@5 (Normalized Discounted Cumulative Gain)**
- Evaluates ranking quality considering position
- Formula: `NDCG = DCG / IDCG` where `DCG = Σ (2^rel - 1) / log2(pos + 1)`
- Justification:
  - Evaluates ranking quality, not just retrieval
  - Penalizes relevant docs appearing lower
  - Standard information retrieval metric
- Interpretation:
  - 1.0 = Perfect ranking
  - 0.7-0.9 = Good ranking
  - <0.4 = Poor ranking

**3. Semantic Similarity (SBERT-based)**
- Measures meaning overlap between generated and reference answers
- Method: Cosine similarity of sentence embeddings
- Justification:
  - Captures meaning beyond word matching
  - Robust to paraphrasing
  - Better for LLM-generated text
  - Uses same model as retrieval (consistency)
- Interpretation:
  - >0.8 = Very high semantic match
  - 0.6-0.8 = Good semantic match
  - <0.4 = Low similarity

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Dataset
FIXED_URLS_COUNT = 200          # Number of fixed URLs
RANDOM_URLS_COUNT = 300         # Number of random URLs

# Chunking
CHUNK_SIZE = 300                # Target chunk size (tokens)
CHUNK_OVERLAP = 50              # Overlap between chunks

# Retrieval
DENSE_TOP_K = 10                # Top-K for dense retrieval
SPARSE_TOP_K = 10               # Top-K for sparse retrieval
RRF_K = 60                      # RRF constant
RRF_TOP_N = 5                   # Final chunks for context

# Models
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "google/flan-t5-base"

# Generation
MAX_NEW_TOKENS = 256            # Max tokens to generate
LLM_TEMPERATURE = 0.7           # Generation temperature
```

## 📈 Performance Tips

1. **GPU Acceleration**: If you have a GPU, the system will automatically use it
2. **Memory**: Close other applications if experiencing memory issues
3. **Speed**: 
   - First query is slower (model loading)
   - Subsequent queries are faster
   - Dense retrieval is typically faster than sparse on GPU
4. **Quality**:
   - Increase `RRF_TOP_N` for more context (but slower)
   - Adjust `DENSE_TOP_K` and `SPARSE_TOP_K` for better recall
   - Lower `LLM_TEMPERATURE` for more focused answers

## 🎯 Dataset Information

### Fixed URLs (200)

The system uses 200 fixed Wikipedia URLs stored in `data/fixed_urls.json`. These URLs:
- Cover diverse topics
- Have minimum 200 words per article
- Remain constant across all runs
- Are automatically generated on first run (or manually specified)

### Random URLs (300)

- Generated fresh for each indexing run
- Provide variety and prevent overfitting
- Also have minimum 200 words
- Stored in `raw_corpus.json` for current run

### Corpus Statistics

After collection, you'll have:
- 500 Wikipedia articles
- ~2,000-5,000 chunks (depending on article lengths)
- Average chunk size: 200-400 tokens
- Total corpus size: ~1-5 million tokens

## 🔍 Evaluation Results

After running evaluation, you'll get:

1. **Overall Metrics**: Mean ± std for all metrics
2. **By Question Type**: Performance breakdown for:
   - Factual questions (40%)
   - Comparative questions (20%)
   - Inferential questions (20%)
   - Multi-hop questions (20%)
3. **Visualizations**:
   - Metric distributions
   - Performance by question type
   - Response time analysis
   - Metric correlations
4. **Detailed Results**: Per-question scores in CSV/JSON

## 🐛 Troubleshooting

### Common Issues

**1. Memory Error during indexing**
```
Solution: Reduce batch size in config.py:
BATCH_SIZE = 16  # Default is 32
```

**2. Wikipedia API rate limiting**
```
Solution: The code includes built-in delays. If issues persist, increase delays in data_collection.py
```

**3. Model download fails**
```
Solution: Ensure stable internet connection. Models are cached after first download.
```

**4. Streamlit won't start**
```bash
# Check if port is in use
streamlit run app.py --server.port 8502
```

**5. CUDA out of memory**
```
Solution: Set USE_GPU = False in config.py to use CPU
```

## 📝 Regenerating Fixed URLs

To generate new fixed URLs:

```bash
python main.py --step collect --generate-new-fixed
```

This will create a new `fixed_urls.json` file.

## 🎓 System Architecture

```
┌─────────────────┐
│  User Query     │
└────────┬────────┘
         │
         ├──────────────────┬──────────────────┐
         ▼                  ▼                  ▼
    ┌─────────┐      ┌──────────┐      ┌──────────┐
    │  Dense  │      │  Sparse  │      │   RRF    │
    │  (FAISS)│      │  (BM25)  │      │ Fusion   │
    └────┬────┘      └─────┬────┘      └─────┬────┘
         │                 │                   │
         └─────────────────┴───────────────────┘
                           │
                           ▼
                  ┌────────────────┐
                  │  Top-N Chunks  │
                  └───────┬────────┘
                          │
                          ▼
                  ┌────────────────┐
                  │  LLM (Flan-T5) │
                  └───────┬────────┘
                          │
                          ▼
                  ┌────────────────┐
                  │  Final Answer  │
                  └────────────────┘
```

## 🤝 Contributing

This is an academic project. For improvements:
1. Experiment with different models
2. Try different chunking strategies
3. Implement additional metrics
4. Enhance the UI

## 📄 License

This project is for educational purposes as part of the Conversational AI course.

## 🙏 Acknowledgments

- Sentence Transformers for embeddings
- FAISS for vector search
- rank-bm25 for sparse retrieval
- Hugging Face for LLM models
- Streamlit for UI framework

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review configuration settings
3. Check logs in `rag_system.log`
4. Verify all dependencies are installed

## 🎉 Quick Test

After installation, run a quick test:

```bash
# Build system (minimal test with fewer URLs - modify config.py first)
python main.py --step all

# Launch UI
streamlit run app.py

# Test query: "What is artificial intelligence?"
```

Expected output:
- Answer generated from Wikipedia content
- 5 retrieved chunks displayed
- Sources with links to Wikipedia
- Timing metrics (<5 seconds typical)

---

**Built with ❤️ for Conversational AI Course**
