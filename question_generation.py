"""
Question Generation Module
Generates evaluation questions from Wikipedia corpus
"""
import json
import random
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
from loguru import logger
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

import config


class QuestionGenerator:
    """Generates questions for evaluation"""
    
    def __init__(self):
        """Initialize question generator"""
        self.chunks = []
        self.qa_pairs = []
        
    def load_chunks(self, filepath: Path = None):
        """Load processed chunks"""
        if filepath is None:
            filepath = config.DATA_DIR / "processed_chunks.json"
        
        with open(filepath, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        
        logger.info(f"Loaded {len(self.chunks)} chunks")
    
    def generate_factual_questions(self, num_questions: int = 40) -> List[Dict]:
        """
        Generate factual questions from chunks
        
        Args:
            num_questions: Number of questions to generate
            
        Returns:
            List of Q&A dictionaries
        """
        questions = []
        
        logger.info(f"Generating {num_questions} factual questions...")
        
        # Select random chunks with sufficient content
        candidate_chunks = [
            c for c in self.chunks 
            if c['word_count'] > 50
        ]
        
        selected_chunks = random.sample(
            candidate_chunks,
            min(num_questions * 2, len(candidate_chunks))
        )
        
        for chunk in tqdm(selected_chunks[:num_questions], desc="Factual questions"):
            # Simple rule-based question generation
            text = chunk['text']
            sentences = text.split('.')[:3]  # First few sentences
            
            if len(sentences) > 0:
                # Create simple factual question
                context = '. '.join(sentences).strip()
                
                # Generate questions based on patterns
                questions_templates = [
                    f"What is mentioned about {chunk['article_title']}?",
                    f"According to the text, what can be said about {chunk['article_title']}?",
                    f"What information is provided about {chunk['article_title']}?",
                ]
                
                question = random.choice(questions_templates)
                
                qa = {
                    "question_id": f"factual_{len(questions)+1}",
                    "question": question,
                    "question_type": "factual",
                    "ground_truth_answer": context,
                    "ground_truth_url": chunk['article_url'],
                    "ground_truth_title": chunk['article_title'],
                    "chunk_id": chunk['chunk_id']
                }
                
                questions.append(qa)
        
        return questions
    
    def generate_comparative_questions(self, num_questions: int = 20) -> List[Dict]:
        """
        Generate comparative questions
        
        Args:
            num_questions: Number of questions to generate
            
        Returns:
            List of Q&A dictionaries
        """
        questions = []
        
        logger.info(f"Generating {num_questions} comparative questions...")
        
        # Get unique articles
        articles = {}
        for chunk in self.chunks:
            url = chunk['article_url']
            if url not in articles:
                articles[url] = {
                    'title': chunk['article_title'],
                    'chunks': []
                }
            articles[url]['chunks'].append(chunk)
        
        article_list = list(articles.values())
        
        for i in tqdm(range(num_questions), desc="Comparative questions"):
            # Select two random articles
            if len(article_list) >= 2:
                art1, art2 = random.sample(article_list, 2)
                
                question = f"How does {art1['title']} compare to {art2['title']}?"
                
                # Ground truth is combination
                ground_truth_url = art1['chunks'][0]['article_url']
                
                qa = {
                    "question_id": f"comparative_{i+1}",
                    "question": question,
                    "question_type": "comparative",
                    "ground_truth_answer": f"Information about {art1['title']} and {art2['title']}",
                    "ground_truth_url": ground_truth_url,
                    "ground_truth_title": art1['title'],
                    "chunk_id": art1['chunks'][0]['chunk_id']
                }
                
                questions.append(qa)
        
        return questions
    
    def generate_inferential_questions(self, num_questions: int = 20) -> List[Dict]:
        """
        Generate inferential questions
        
        Args:
            num_questions: Number of questions to generate
            
        Returns:
            List of Q&A dictionaries
        """
        questions = []
        
        logger.info(f"Generating {num_questions} inferential questions...")
        
        candidate_chunks = [
            c for c in self.chunks 
            if c['word_count'] > 80
        ]
        
        selected_chunks = random.sample(
            candidate_chunks,
            min(num_questions, len(candidate_chunks))
        )
        
        for i, chunk in enumerate(tqdm(selected_chunks, desc="Inferential questions")):
            # Create why/how questions
            templates = [
                f"Why is {chunk['article_title']} significant?",
                f"How does {chunk['article_title']} work?",
                f"What are the implications of {chunk['article_title']}?",
            ]
            
            question = random.choice(templates)
            
            qa = {
                "question_id": f"inferential_{i+1}",
                "question": question,
                "question_type": "inferential",
                "ground_truth_answer": chunk['text'][:300],
                "ground_truth_url": chunk['article_url'],
                "ground_truth_title": chunk['article_title'],
                "chunk_id": chunk['chunk_id']
            }
            
            questions.append(qa)
        
        return questions
    
    def generate_multihop_questions(self, num_questions: int = 20) -> List[Dict]:
        """
        Generate multi-hop questions
        
        Args:
            num_questions: Number of questions to generate
            
        Returns:
            List of Q&A dictionaries
        """
        questions = []
        
        logger.info(f"Generating {num_questions} multi-hop questions...")
        
        # Group chunks by article
        articles = {}
        for chunk in self.chunks:
            url = chunk['article_url']
            if url not in articles:
                articles[url] = {
                    'title': chunk['article_title'],
                    'chunks': []
                }
            articles[url]['chunks'].append(chunk)
        
        article_list = [a for a in articles.values() if len(a['chunks']) >= 2]
        
        for i in tqdm(range(min(num_questions, len(article_list))), desc="Multi-hop questions"):
            article = random.choice(article_list)
            
            # Multi-hop question requires connecting information
            question = f"What are the key aspects and details about {article['title']}?"
            
            qa = {
                "question_id": f"multihop_{i+1}",
                "question": question,
                "question_type": "multi-hop",
                "ground_truth_answer": article['chunks'][0]['text'][:300],
                "ground_truth_url": article['chunks'][0]['article_url'],
                "ground_truth_title": article['title'],
                "chunk_id": article['chunks'][0]['chunk_id']
            }
            
            questions.append(qa)
        
        return questions
    
    def generate_dataset(self, num_questions: int = None) -> List[Dict]:
        """
        Generate complete evaluation dataset
        
        Args:
            num_questions: Total number of questions (default: config.NUM_QUESTIONS)
            
        Returns:
            List of Q&A dictionaries
        """
        if num_questions is None:
            num_questions = config.NUM_QUESTIONS
        
        # Load chunks if not loaded
        if not self.chunks:
            self.load_chunks()
        
        # Generate different question types
        factual = self.generate_factual_questions(int(num_questions * 0.4))
        comparative = self.generate_comparative_questions(int(num_questions * 0.2))
        inferential = self.generate_inferential_questions(int(num_questions * 0.2))
        multihop = self.generate_multihop_questions(int(num_questions * 0.2))
        
        # Combine all questions
        all_questions = factual + comparative + inferential + multihop
        
        # Shuffle
        random.shuffle(all_questions)
        
        # Limit to requested number
        all_questions = all_questions[:num_questions]
        
        # Add sequential IDs
        for i, qa in enumerate(all_questions):
            qa['question_id'] = f"q_{i+1:03d}"
        
        self.qa_pairs = all_questions
        
        logger.info(f"Generated {len(all_questions)} questions")
        logger.info(f"Factual: {len(factual)}, Comparative: {len(comparative)}, "
                   f"Inferential: {len(inferential)}, Multi-hop: {len(multihop)}")
        
        return all_questions
    
    def save_dataset(self, filepath: Path = None):
        """
        Save questions dataset to file
        
        Args:
            filepath: Path to save file
        """
        if filepath is None:
            filepath = config.QUESTIONS_FILE
        
        dataset = {
            "metadata": {
                "total_questions": len(self.qa_pairs),
                "question_types": config.QUESTION_TYPES,
                "created_at": "2026-01-28"
            },
            "questions": self.qa_pairs
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(self.qa_pairs)} questions to {filepath}")
    
    def load_dataset(self, filepath: Path = None) -> List[Dict]:
        """
        Load questions dataset from file
        
        Args:
            filepath: Path to load file
            
        Returns:
            List of Q&A dictionaries
        """
        if filepath is None:
            filepath = config.QUESTIONS_FILE
        
        with open(filepath, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        self.qa_pairs = dataset['questions']
        
        logger.info(f"Loaded {len(self.qa_pairs)} questions from {filepath}")
        return self.qa_pairs


def main():
    """Main function for testing"""
    generator = QuestionGenerator()
    
    # Generate questions
    questions = generator.generate_dataset(100)
    
    # Save dataset
    generator.save_dataset()
    
    # Print samples
    print(f"\nGenerated {len(questions)} questions\n")
    print("Sample questions:")
    for qtype in config.QUESTION_TYPES:
        sample = next((q for q in questions if q['question_type'] == qtype), None)
        if sample:
            print(f"\n{qtype.upper()}:")
            print(f"Q: {sample['question']}")
            print(f"Source: {sample['ground_truth_title']}")


if __name__ == "__main__":
    main()
