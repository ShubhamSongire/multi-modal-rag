"""
Hybrid RAG System
Combines dense and sparse retrieval with RRF and LLM generation
"""
import time
from typing import List, Dict, Tuple
from collections import defaultdict
from loguru import logger

import config


class HybridRAG:
    """Hybrid Retrieval-Augmented Generation system"""
    
    def __init__(self, load_existing: bool = True):
        """
        Initialize Hybrid RAG system
        
        Args:
            load_existing: Load existing indices if available
        """
        logger.info("Initializing Hybrid RAG System...")
        
        # Initialize retrievers (lazy loading)
        self.dense_retriever = None
        self.sparse_retriever = None
        self.retrievers_loaded = False
        
        if load_existing:
            self.load_indices()
        
        # Initialize LLM (deferred until needed)
        self.llm_tokenizer = None
        self.llm_model = None
        self.model_type = None
        self.llm_loaded = False
    
    def _init_retrievers(self):
        """Initialize retrievers on first use (lazy loading)"""
        if self.retrievers_loaded:
            return
        
        logger.info("Initializing retrievers...")
        from dense_retrieval import DenseRetriever
        from sparse_retrieval import SparseRetriever
        
        self.dense_retriever = DenseRetriever()
        self.sparse_retriever = SparseRetriever()
        self.retrievers_loaded = True
    
    def load_indices(self):
        """Load existing indices"""
        self._init_retrievers()
        logger.info("Loading existing indices...")
        self.dense_retriever.load_index()
        self.sparse_retriever.load_index()
    
    def build_indices(self, chunks: List[Dict]):
        """
        Build both dense and sparse indices
        
        Args:
            chunks: List of chunk dictionaries
        """
        self._init_retrievers()
        logger.info("Building indices...")
        
        # Build dense index
        self.dense_retriever.build_index(chunks)
        self.dense_retriever.save_index()
        
        # Build sparse index
        self.sparse_retriever.build_index(chunks)
        self.sparse_retriever.save_index()
        
        logger.info("Indices built successfully")
    
    def load_llm(self):
        """Load LLM for response generation (lazy loading on first call)"""
        if self.llm_loaded:
            return  # Already loaded
        
        logger.info(f"Loading LLM: {config.LLM_MODEL_NAME}")
        
        # Import transformers and torch only when needed
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
        import torch
        
        try:
            self.llm_tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL_NAME)
            
            # Determine if it's a seq2seq or causal LM
            if "t5" in config.LLM_MODEL_NAME.lower() or "flan" in config.LLM_MODEL_NAME.lower():
                self.llm_model = AutoModelForSeq2SeqLM.from_pretrained(config.LLM_MODEL_NAME)
                self.model_type = "seq2seq"
            else:
                self.llm_model = AutoModelForCausalLM.from_pretrained(config.LLM_MODEL_NAME)
                self.model_type = "causal"
            
            # Move to GPU if available
            if config.USE_GPU and torch.cuda.is_available():
                self.llm_model = self.llm_model.to('cuda')
                logger.info("LLM loaded on GPU")
            else:
                logger.info("LLM loaded on CPU")
            
            self.llm_loaded = True
                
        except Exception as e:
            logger.error(f"Error loading LLM: {e}")
            raise
    
    def reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[Dict, float]],
        sparse_results: List[Tuple[Dict, float]],
        k: int = None
    ) -> List[Tuple[Dict, float]]:
        """
        Combine results using Reciprocal Rank Fusion
        
        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            k: RRF constant (default: 60)
            
        Returns:
            List of (chunk, rrf_score) tuples sorted by score
        """
        if k is None:
            k = config.RRF_K
        
        # Calculate RRF scores
        rrf_scores = defaultdict(float)
        chunk_map = {}
        
        # Process dense results
        for rank, (chunk, _) in enumerate(dense_results, start=1):
            chunk_id = chunk['chunk_id']
            rrf_scores[chunk_id] += 1 / (k + rank)
            chunk_map[chunk_id] = chunk
        
        # Process sparse results
        for rank, (chunk, _) in enumerate(sparse_results, start=1):
            chunk_id = chunk['chunk_id']
            rrf_scores[chunk_id] += 1 / (k + rank)
            chunk_map[chunk_id] = chunk
        
        # Sort by RRF score
        sorted_chunks = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Return as list of (chunk, score) tuples
        results = [
            (chunk_map[chunk_id], score)
            for chunk_id, score in sorted_chunks
        ]
        
        return results
    
    def retrieve(
        self,
        query: str,
        top_k_dense: int = None,
        top_k_sparse: int = None,
        top_n_final: int = None
    ) -> Dict:
        """
        Retrieve relevant chunks using hybrid approach
        
        Args:
            query: Search query
            top_k_dense: Top-K for dense retrieval
            top_k_sparse: Top-K for sparse retrieval
            top_n_final: Final number of chunks after RRF
            
        Returns:
            Dictionary with retrieval results
        """
        self._init_retrievers()
        
        if top_k_dense is None:
            top_k_dense = config.DENSE_TOP_K
        if top_k_sparse is None:
            top_k_sparse = config.SPARSE_TOP_K
        if top_n_final is None:
            top_n_final = config.RRF_TOP_N
        
        start_time = time.time()
        
        # Dense retrieval
        dense_start = time.time()
        dense_results = self.dense_retriever.retrieve(query, top_k_dense)
        dense_time = time.time() - dense_start
        
        # Sparse retrieval
        sparse_start = time.time()
        sparse_results = self.sparse_retriever.retrieve(query, top_k_sparse)
        sparse_time = time.time() - sparse_start
        
        # RRF fusion
        rrf_start = time.time()
        rrf_results = self.reciprocal_rank_fusion(dense_results, sparse_results)
        rrf_time = time.time() - rrf_start
        
        # Select top-N
        final_results = rrf_results[:top_n_final]
        
        total_time = time.time() - start_time
        
        return {
            "query": query,
            "dense_results": dense_results,
            "sparse_results": sparse_results,
            "rrf_results": final_results,
            "timing": {
                "dense": dense_time,
                "sparse": sparse_time,
                "rrf": rrf_time,
                "total": total_time
            }
        }
    
    def generate_response(
        self,
        query: str,
        context_chunks: List[Dict]
    ) -> Dict:
        """
        Generate response using LLM
        
        Args:
            query: User query
            context_chunks: List of relevant chunks
            
        Returns:
            Dictionary with generated response and metadata
        """
        import torch
        
        # Lazy load LLM on first call
        if not self.llm_loaded:
            self.load_llm()
        
        start_time = time.time()
        
        # Prepare context
        context_texts = [chunk['text'] for chunk in context_chunks]
        context = "\n\n".join(context_texts)
        
        # Create prompt optimized for Flan-T5
        prompt = f"""Please answer the following question based on the given context.

Context:
{context}

Question: {query}

Answer:"""
        
        # Generate response
        try:
            inputs = self.llm_tokenizer(
                prompt,
                return_tensors="pt",
                max_length=config.MAX_CONTEXT_LENGTH,
                truncation=True
            )
            
            if config.USE_GPU and torch.cuda.is_available():
                inputs = {k: v.to('cuda') for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    temperature=config.LLM_TEMPERATURE,
                    do_sample=True,  # Enable sampling for more natural responses
                    top_p=0.9,
                    num_beams=1,      # Use simple sampling
                    early_stopping=False,
                    pad_token_id=self.llm_tokenizer.eos_token_id
                )
            
            # Decode response
            if self.model_type == "seq2seq":
                response = self.llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
            else:
                # For causal LM, skip the input tokens
                response = self.llm_tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
            
            response = response.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            response = f"Error generating response: {str(e)}"
        
        generation_time = time.time() - start_time
        
        return {
            "response": response,
            "generation_time": generation_time,
            "model": config.LLM_MODEL_NAME
        }
    
    def query(self, query: str) -> Dict:
        """
        Complete RAG pipeline: retrieve and generate
        
        Args:
            query: User query
            
        Returns:
            Complete results including retrieval and generation
        """
        logger.info(f"Processing query: {query}")
        
        # Retrieve relevant chunks
        retrieval_results = self.retrieve(query)
        
        # Extract top chunks for generation
        top_chunks = [chunk for chunk, score in retrieval_results['rrf_results']]
        
        # Generate response
        generation_results = self.generate_response(query, top_chunks)
        
        # Combine results
        return {
            "query": query,
            "answer": generation_results['response'],
            "retrieval": retrieval_results,
            "generation": generation_results,
            "total_time": retrieval_results['timing']['total'] + generation_results['generation_time']
        }


def main():
    """Main function for testing"""
    # Initialize RAG system
    rag = HybridRAG(load_existing=True)
    
    # Test query
    query = "What is artificial intelligence and how does it work?"
    results = rag.query(query)
    
    print(f"\nQuery: {query}")
    print(f"\nAnswer: {results['answer']}")
    print(f"\nTotal Time: {results['total_time']:.2f}s")
    print(f"\nTop Retrieved Chunks:")
    for i, (chunk, score) in enumerate(results['retrieval']['rrf_results'], 1):
        print(f"{i}. [{chunk['article_title']}] RRF Score: {score:.4f}")


if __name__ == "__main__":
    main()
