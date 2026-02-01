"""
Text Preprocessing and Chunking Module
Handles text cleaning and splitting into chunks
"""
import re
import json
import uuid
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
from loguru import logger
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

import config

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class TextPreprocessor:
    """Preprocesses and chunks Wikipedia articles"""
    
    def __init__(self):
        """Initialize preprocessor"""
        pass
    
    def clean_text(self, text: str) -> str:
        """
        Clean Wikipedia text
        
        Args:
            text: Raw text from Wikipedia
            
        Returns:
            Cleaned text
        """
        # Remove special characters and extra whitespace
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Remove Wikipedia-specific artifacts
        text = re.sub(r'\[edit\]', '', text)
        text = re.sub(r'\[\d+\]', '', text)  # Remove citation numbers
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        return text.strip()
    
    def count_tokens(self, text: str) -> int:
        """
        Approximate token count (words as proxy)
        
        Args:
            text: Input text
            
        Returns:
            Token count
        """
        return len(word_tokenize(text))
    
    def create_chunks(
        self, 
        text: str, 
        chunk_size: int = None,
        overlap: int = None
    ) -> List[str]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Input text
            chunk_size: Target chunk size in tokens
            overlap: Overlap size in tokens
            
        Returns:
            List of text chunks
        """
        if chunk_size is None:
            chunk_size = config.CHUNK_SIZE
        if overlap is None:
            overlap = config.CHUNK_OVERLAP
        
        # Split into sentences
        sentences = sent_tokenize(text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # Check if adding this sentence exceeds chunk size
            if current_size + sentence_tokens > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append(chunk_text)
                
                # Start new chunk with overlap
                # Keep last few sentences for overlap
                overlap_sentences = []
                overlap_size = 0
                
                for sent in reversed(current_chunk):
                    sent_size = self.count_tokens(sent)
                    if overlap_size + sent_size <= overlap:
                        overlap_sentences.insert(0, sent)
                        overlap_size += sent_size
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_size = overlap_size
            
            current_chunk.append(sentence)
            current_size += sentence_tokens
        
        # Add final chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def process_corpus(self, corpus: List[Dict]) -> List[Dict]:
        """
        Process entire corpus into chunks with metadata
        
        Args:
            corpus: List of article dictionaries
            
        Returns:
            List of chunk dictionaries
        """
        all_chunks = []
        
        logger.info(f"Processing {len(corpus)} articles into chunks...")
        
        for article in tqdm(corpus, desc="Processing articles"):
            # Clean text
            cleaned_text = self.clean_text(article['text'])
            
            # Create chunks
            chunks = self.create_chunks(cleaned_text)
            
            # Create chunk documents with metadata
            for i, chunk_text in enumerate(chunks):
                chunk_doc = {
                    "chunk_id": str(uuid.uuid4()),
                    "article_url": article['url'],
                    "article_title": article['title'],
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "text": chunk_text,
                    "word_count": len(chunk_text.split()),
                    "token_count": self.count_tokens(chunk_text)
                }
                all_chunks.append(chunk_doc)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(corpus)} articles")
        logger.info(f"Average chunks per article: {len(all_chunks)/len(corpus):.1f}")
        
        # Save processed chunks
        chunks_path = config.DATA_DIR / "processed_chunks.json"
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved processed chunks to {chunks_path}")
        
        return all_chunks
    
    def load_processed_chunks(self) -> List[Dict]:
        """
        Load processed chunks from file
        
        Returns:
            List of chunk dictionaries
        """
        chunks_path = config.DATA_DIR / "processed_chunks.json"
        
        if not chunks_path.exists():
            logger.error(f"Processed chunks file not found: {chunks_path}")
            return []
        
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        
        logger.info(f"Loaded {len(chunks)} chunks from {chunks_path}")
        return chunks


def main():
    """Main function for testing"""
    # Load raw corpus
    corpus_path = config.DATA_DIR / "raw_corpus.json"
    
    if not corpus_path.exists():
        logger.error("Raw corpus not found. Run data_collection.py first.")
        return
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus = json.load(f)
    
    # Process corpus
    preprocessor = TextPreprocessor()
    chunks = preprocessor.process_corpus(corpus)
    
    # Statistics
    print(f"\nChunk Statistics:")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average tokens per chunk: {sum(c['token_count'] for c in chunks)/len(chunks):.1f}")
    print(f"Min tokens: {min(c['token_count'] for c in chunks)}")
    print(f"Max tokens: {max(c['token_count'] for c in chunks)}")


if __name__ == "__main__":
    main()
