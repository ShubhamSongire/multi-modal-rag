"""
Sparse Keyword Retrieval Module
Implements BM25 algorithm for keyword-based search
"""
import json
import pickle
from typing import List, Dict, Tuple
from pathlib import Path
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from loguru import logger

import config


class SparseRetriever:
    """Sparse retrieval using BM25 algorithm"""
    
    def __init__(self):
        """Initialize BM25 retriever"""
        self.bm25 = None
        self.chunks = []
        self.tokenized_corpus = []
        
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25
        
        Args:
            text: Input text
            
        Returns:
            List of tokens (lowercase)
        """
        tokens = word_tokenize(text.lower())
        # Filter out punctuation and very short tokens
        tokens = [t for t in tokens if len(t) > 1 and t.isalnum()]
        return tokens
    
    def build_index(self, chunks: List[Dict]) -> None:
        """
        Build BM25 index from chunks
        
        Args:
            chunks: List of chunk dictionaries with 'text' field
        """
        self.chunks = chunks
        
        logger.info(f"Building BM25 index for {len(chunks)} chunks...")
        
        # Tokenize all chunks
        self.tokenized_corpus = [
            self.tokenize(chunk['text'])
            for chunk in chunks
        ]
        
        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        logger.info("BM25 index built successfully")
    
    def save_index(self, filepath: Path = None) -> None:
        """
        Save BM25 index to disk
        
        Args:
            filepath: Path to save index
        """
        if filepath is None:
            filepath = config.BM25_INDEX_PATH
        
        index_data = {
            'bm25': self.bm25,
            'chunks': self.chunks,
            'tokenized_corpus': self.tokenized_corpus
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(index_data, f)
        
        logger.info(f"BM25 index saved to {filepath}")
    
    def load_index(self, filepath: Path = None) -> None:
        """
        Load BM25 index from disk
        
        Args:
            filepath: Path to load index from
        """
        if filepath is None:
            filepath = config.BM25_INDEX_PATH
        
        if not filepath.exists():
            logger.error(f"BM25 index not found: {filepath}")
            return
        
        with open(filepath, 'rb') as f:
            index_data = pickle.load(f)
        
        self.bm25 = index_data['bm25']
        self.chunks = index_data['chunks']
        self.tokenized_corpus = index_data['tokenized_corpus']
        
        logger.info(f"BM25 index loaded from {filepath} with {len(self.chunks)} chunks")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """
        Retrieve top-k most relevant chunks using BM25
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (chunk_dict, score) tuples
        """
        if top_k is None:
            top_k = config.SPARSE_TOP_K
        
        if self.bm25 is None:
            logger.error("BM25 index not built or loaded")
            return []
        
        # Tokenize query
        tokenized_query = self.tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = scores.argsort()[-top_k:][::-1]
        
        # Prepare results
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            score = float(scores[idx])
            results.append((chunk, score))
        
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
            "method": "sparse",
            "algorithm": "BM25",
            "top_k": top_k or config.SPARSE_TOP_K,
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
    retriever = SparseRetriever()
    retriever.build_index(chunks)
    retriever.save_index()
    
    # Test retrieval
    query = "What is artificial intelligence?"
    results = retriever.retrieve(query, top_k=5)
    
    print(f"\nQuery: {query}\n")
    print("Top 5 BM25 Results:")
    for i, (chunk, score) in enumerate(results, 1):
        print(f"\n{i}. Score: {score:.4f}")
        print(f"   Title: {chunk['article_title']}")
        print(f"   Text: {chunk['text'][:200]}...")


if __name__ == "__main__":
    main()
