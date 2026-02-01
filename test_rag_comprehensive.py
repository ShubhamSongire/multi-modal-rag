#!/usr/bin/env python3
"""
Comprehensive Test Suite for RAG System
Tests various aspects of the retrieval and generation pipeline
"""
import json
import time
from pathlib import Path
from hybrid_rag import HybridRAG
import config

class RAGTestSuite:
    def __init__(self):
        self.rag = HybridRAG(load_existing=True)
        self.results = []
        
    def load_sample_articles(self):
        """Load sample articles to understand dataset content"""
        with open(config.DATA_DIR / 'raw_corpus.json', 'r') as f:
            corpus = json.load(f)
        return corpus[:20]  # First 20 articles
    
    def test_basic_functionality(self):
        """Test 1: Basic system functionality"""
        print("=" * 60)
        print("TEST 1: BASIC FUNCTIONALITY")
        print("=" * 60)
        
        test_cases = [
            # Test with known working query
            {
                "query": "Who is Stephen Hawking?",
                "expected": "Should return physicist information"
            },
            # Test with articles likely in dataset
            {
                "query": "What is Monte Carlo tree search?", 
                "expected": "Should return algorithm information"
            },
            # Test with likely unavailable information
            {
                "query": "How does machine learning work?",
                "expected": "Should say cannot answer from context"
            }
        ]
        
        for i, test in enumerate(test_cases, 1):
            print(f"\n{i}. Query: {test['query']}")
            print(f"   Expected: {test['expected']}")
            
            start_time = time.time()
            result = self.rag.query(test['query'])
            duration = time.time() - start_time
            
            print(f"   Answer: {result['answer'][:100]}...")
            print(f"   Duration: {duration:.2f}s")
            print(f"   Retrieval score: {result['retrieval']['rrf_results'][0][1] if result['retrieval']['rrf_results'] else 0:.4f}")
            
            self.results.append({
                "test": "basic_functionality",
                "query": test['query'],
                "answer": result['answer'],
                "duration": duration,
                "top_score": result['retrieval']['rrf_results'][0][1] if result['retrieval']['rrf_results'] else 0
            })
    
    def test_retrieval_quality(self):
        """Test 2: Retrieval system quality"""
        print("\n" + "=" * 60)
        print("TEST 2: RETRIEVAL QUALITY")
        print("=" * 60)
        
        # Sample articles to create good test queries
        articles = self.load_sample_articles()
        
        test_queries = []
        for article in articles[:5]:
            # Create a query from the article title
            title = article['title']
            if len(title.split()) > 1:  # Skip single word titles
                test_queries.append(f"What is {title}?")
                test_queries.append(f"Tell me about {title}")
        
        for query in test_queries[:6]:  # Test 6 queries
            print(f"\nQuery: {query}")
            
            retrieval_result = self.rag.retrieve(query)
            
            # Show top 3 results
            for i, (chunk, score) in enumerate(retrieval_result['rrf_results'][:3], 1):
                print(f"  {i}. [{chunk['article_title']}] Score: {score:.4f}")
                print(f"     Text: {chunk['text'][:80]}...")
            
            print(f"  Timing - Dense: {retrieval_result['timing']['dense']:.3f}s, "
                  f"Sparse: {retrieval_result['timing']['sparse']:.3f}s, "
                  f"RRF: {retrieval_result['timing']['rrf']:.3f}s")
    
    def test_edge_cases(self):
        """Test 3: Edge cases and error handling"""
        print("\n" + "=" * 60)
        print("TEST 3: EDGE CASES")
        print("=" * 60)
        
        edge_cases = [
            # Empty/minimal queries
            {"query": "", "description": "Empty query"},
            {"query": "a", "description": "Single character"},
            {"query": "what?", "description": "Question without content"},
            
            # Very long query
            {"query": "What is the relationship between " * 20 + "artificial intelligence?", 
             "description": "Very long query"},
            
            # Special characters
            {"query": "What is @#$%^&*()?", "description": "Special characters"},
            
            # Non-English (if relevant)
            {"query": "¿Qué es la inteligencia artificial?", "description": "Spanish query"},
        ]
        
        for test in edge_cases:
            print(f"\n{test['description']}: '{test['query'][:50]}{'...' if len(test['query']) > 50 else ''}'")
            try:
                start_time = time.time()
                result = self.rag.query(test['query'])
                duration = time.time() - start_time
                
                print(f"  Status: SUCCESS")
                print(f"  Answer: {result['answer'][:80]}{'...' if len(result['answer']) > 80 else ''}")
                print(f"  Duration: {duration:.2f}s")
                
            except Exception as e:
                print(f"  Status: ERROR - {str(e)}")
    
    def test_dataset_coverage(self):
        """Test 4: Dataset coverage analysis"""
        print("\n" + "=" * 60)
        print("TEST 4: DATASET COVERAGE ANALYSIS")
        print("=" * 60)
        
        # Load corpus
        with open(config.DATA_DIR / 'raw_corpus.json', 'r') as f:
            corpus = json.load(f)
        
        # Analyze topics
        topics = {
            'People': ['person', 'people', 'actor', 'politician', 'scientist', 'writer'],
            'Places': ['city', 'country', 'mountain', 'river', 'park', 'museum'],
            'Science': ['physics', 'chemistry', 'biology', 'research', 'theory'],
            'Technology': ['computer', 'software', 'algorithm', 'system', 'technology'],
            'Arts': ['music', 'film', 'book', 'art', 'painting', 'novel'],
            'Sports': ['football', 'baseball', 'basketball', 'sport', 'team', 'player']
        }
        
        print(f"Total articles: {len(corpus)}")
        
        for topic, keywords in topics.items():
            related_articles = []
            for article in corpus:
                title = article['title'].lower()
                content = article.get('content', '').lower()
                if any(keyword in title or keyword in content[:500] for keyword in keywords):
                    related_articles.append(article['title'])
            
            print(f"\n{topic}: {len(related_articles)} articles")
            if related_articles:
                print(f"  Examples: {', '.join(related_articles[:3])}")
                
                # Test a query for this topic
                query = f"Tell me about {related_articles[0]}"
                try:
                    result = self.rag.query(query)
                    answer_quality = "Good" if len(result['answer']) > 50 and "cannot answer" not in result['answer'].lower() else "Poor"
                    print(f"  Test query: '{query}'")
                    print(f"  Answer quality: {answer_quality}")
                except:
                    print(f"  Test query failed")
    
    def test_performance_benchmarks(self):
        """Test 5: Performance benchmarks"""
        print("\n" + "=" * 60)
        print("TEST 5: PERFORMANCE BENCHMARKS")
        print("=" * 60)
        
        # Test queries of different lengths
        queries = [
            "Who?",  # Short
            "Who is Stephen Hawking?",  # Medium
            "Can you explain the detailed history and significance of the Monte Carlo tree search algorithm in artificial intelligence?",  # Long
        ]
        
        for query in queries:
            print(f"\nQuery ({len(query)} chars): {query}")
            
            times = []
            for _ in range(3):  # Run 3 times for average
                start_time = time.time()
                result = self.rag.query(query)
                duration = time.time() - start_time
                times.append(duration)
            
            avg_time = sum(times) / len(times)
            print(f"  Average time: {avg_time:.2f}s")
            print(f"  Answer length: {len(result['answer'])} chars")
    
    def generate_good_test_questions(self):
        """Generate test questions likely to work with current dataset"""
        print("\n" + "=" * 60)
        print("SUGGESTED GOOD TEST QUESTIONS FOR CURRENT DATASET")
        print("=" * 60)
        
        # Load articles and create good questions
        with open(config.DATA_DIR / 'raw_corpus.json', 'r') as f:
            corpus = json.load(f)
        
        good_questions = []
        
        # Find articles with substantial content
        substantial_articles = []
        for article in corpus:
            if len(article.get('content', '')) > 1000:  # Articles with good content
                substantial_articles.append(article)
        
        # Generate questions for first 10 substantial articles
        for article in substantial_articles[:10]:
            title = article['title']
            good_questions.extend([
                f"What is {title}?",
                f"Tell me about {title}",
                f"Who is {title}?" if any(word in title.lower() for word in ['person', 'people']) else f"What is {title}?",
            ])
        
        print("Recommended test questions for your current dataset:")
        for i, question in enumerate(good_questions[:15], 1):
            print(f"{i:2d}. {question}")
        
        return good_questions[:15]
    
    def run_all_tests(self):
        """Run all test suites"""
        print("🧪 STARTING COMPREHENSIVE RAG TESTING")
        print("=" * 80)
        
        start_time = time.time()
        
        try:
            self.test_basic_functionality()
            self.test_retrieval_quality()
            self.test_edge_cases()
            self.test_dataset_coverage()
            self.test_performance_benchmarks()
            good_questions = self.generate_good_test_questions()
            
            total_time = time.time() - start_time
            
            print("\n" + "=" * 80)
            print("🏁 TESTING COMPLETE")
            print("=" * 80)
            print(f"Total testing time: {total_time:.2f} seconds")
            print(f"Tests completed: 5/5")
            
            # Save good questions for UI
            with open('recommended_questions.json', 'w') as f:
                json.dump(good_questions, f, indent=2)
            print(f"\n✅ Saved {len(good_questions)} recommended questions to 'recommended_questions.json'")
            
        except Exception as e:
            print(f"❌ Testing failed with error: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function"""
    tester = RAGTestSuite()
    tester.run_all_tests()

if __name__ == "__main__":
    main()