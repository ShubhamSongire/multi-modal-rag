"""
Dense Vector Retrieval Module
Implements semantic search using sentence embeddings and FAISS
"""
import json
import pickle
from typing import List, Dict, Tuple
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
from loguru import logger

import config


class DenseRetriever:
    """Dense vector retrieval using sentence embeddings"""
    
    def __init__(self, model_name: str = None):
        """
        Initialize dense retriever
        
        Args:
            model_name: Name of sentence transformer model
        """
        self.model_name = model_name or config.DENSE_MODEL_NAME
        logger.info(f"Loading dense retrieval model: {self.model_name}")
        
        self.model = SentenceTransformer(self.model_name)
        self.index = None
        self.chunks = []
        self.chunk_embeddings = None
        
    def encode_texts(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """
        Encode texts into embeddings
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            
        Returns:
            Numpy array of embeddings
        """
        if batch_size is None:
            batch_size = config.BATCH_SIZE
        
        logger.info(f"Encoding {len(texts)} texts...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def build_index(self, chunks: List[Dict]) -> None:
        """
        Build FAISS index from chunks
        
        Args:
            chunks: List of chunk dictionaries with 'text' field
        """
        self.chunks = chunks
        
        # Extract texts
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings
        self.chunk_embeddings = self.encode_texts(texts)
        
        # Build FAISS index
        logger.info("Building FAISS index...")
        dimension = self.chunk_embeddings.shape[1]
        
        # Use IndexFlatIP for cosine similarity (after normalization)
        self.index = faiss.IndexFlatIP(dimension)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.chunk_embeddings)
        
        # Add to index
        self.index.add(self.chunk_embeddings)
        
        logger.info(f"FAISS index built with {self.index.ntotal} vectors")
    
    def save_index(self, index_dir: Path = None) -> None:
        """
        Save FAISS index and chunks to disk
        
        Args:
            index_dir: Directory to save index
        """
        if index_dir is None:
            index_dir = config.VECTOR_DB_PATH
        
        index_dir.mkdir(exist_ok=True, parents=True)
        
        # Save FAISS index
        index_path = index_dir / "faiss.index"
        faiss.write_index(self.index, str(index_path))
        
        # Save chunks metadata
        chunks_path = index_dir / "chunks_metadata.json"
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)
        
        # Save embeddings
        embeddings_path = index_dir / "embeddings.npy"
        np.save(embeddings_path, self.chunk_embeddings)
        
        # Save model name
        config_path = index_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump({"model_name": self.model_name}, f)
        
        logger.info(f"Index saved to {index_dir}")
    
    def load_index(self, index_dir: Path = None) -> None:
        """
        Load FAISS index from disk
        
        Args:
            index_dir: Directory to load index from
        """
        if index_dir is None:
            index_dir = config.VECTOR_DB_PATH
        
        if not index_dir.exists():
            logger.error(f"Index directory not found: {index_dir}")
            return
        
        # Load FAISS index
        index_path = index_dir / "faiss.index"
        self.index = faiss.read_index(str(index_path))
        
        # Load chunks metadata
        chunks_path = index_dir / "chunks_metadata.json"
        with open(chunks_path, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        
        # Load embeddings
        embeddings_path = index_dir / "embeddings.npy"
        self.chunk_embeddings = np.load(embeddings_path)
        
        logger.info(f"Index loaded from {index_dir} with {len(self.chunks)} chunks")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """
        Retrieve top-k most similar chunks
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (chunk_dict, score) tuples
        """
        if top_k is None:
            top_k = config.DENSE_TOP_K
        
        if self.index is None:
            logger.error("Index not built or loaded")
            return []
        
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            chunk = self.chunks[idx].copy()
            results.append((chunk, float(score)))
        
        return results
    
    def retrieve_with_details(self, query: str, top_k: int = None) -> Dict:
        """
        Retrieve chunks with detailed information
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            Dictionary with results and metadata
        """
        results = self.retrieve(query, top_k)
        
        return {
            "query": query,
            "method": "dense",
            "model": self.model_name,
            "top_k": top_k or config.DENSE_TOP_K,
            "results": [
                {
                    "rank": i + 1,
                    "chunk": chunk,
                    "score": score,
                    "url": chunk['article_url'],
                    "title": chunk['article_title']
                }
                for i, (chunk, score) in enumerate(results)
            ]
        }


def main():
    """Main function for testing"""
    # Load processed chunks
    from preprocessing import TextPreprocessor
    
    preprocessor = TextPreprocessor()
    chunks = preprocessor.load_processed_chunks()
    
    if not chunks:
        logger.error("No chunks found. Run preprocessing.py first.")
        return
    
    # Build index
    retriever = DenseRetriever()
    retriever.build_index(chunks)
    retriever.save_index()
    
    # Test retrieval
    query = "What is artificial intelligence?"
    results = retriever.retrieve(query, top_k=5)
    
    print(f"\nQuery: {query}\n")
    print("Top 5 Results:")
    for i, (chunk, score) in enumerate(results, 1):
        print(f"\n{i}. Score: {score:.4f}")
        print(f"   Title: {chunk['article_title']}")
        print(f"   Text: {chunk['text'][:200]}...")


if __name__ == "__main__":
    main()
