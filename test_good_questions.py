#!/usr/bin/env python3
"""
Quick Test Script for Good Questions
Tests the recommended questions to verify they work well
"""
import json
from hybrid_rag import HybridRAG

def test_recommended_questions():
    """Test all recommended questions"""
    
    # Load recommended questions
    try:
        with open('recommended_questions.json', 'r') as f:
            questions = json.load(f)
    except FileNotFoundError:
        questions = [
            "Who is Stephen Hawking?",
            "What is Monte Carlo tree search?", 
            "What is Harry Boye Karlsen?",
            "Tell me about Hair museum?",
            "What is Minimal model program?",
            "Who is J. I. Packer?"
        ]
    
    print("🧪 Testing Recommended Questions")
    print("=" * 60)
    
    # Initialize RAG
    rag = HybridRAG(load_existing=True)
    
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n{i:2d}. Question: {question}")
        
        try:
            result = rag.query(question)
            answer = result['answer']
            duration = result['total_time']
            
            # Evaluate answer quality
            if len(answer) > 50 and "cannot answer" not in answer.lower():
                quality = "✅ GOOD"
                color = "green"
            elif "cannot answer" in answer.lower():
                quality = "⚠️  NO_CONTEXT"
                color = "yellow" 
            else:
                quality = "❌ POOR"
                color = "red"
            
            print(f"    Answer: {answer}")
            print(f"    Quality: {quality}")
            print(f"    Time: {duration:.2f}s")
            
            results.append({
                "question": question,
                "answer": answer,
                "quality": quality,
                "duration": duration
            })
            
        except Exception as e:
            print(f"    ❌ ERROR: {e}")
            results.append({
                "question": question,
                "answer": f"ERROR: {e}",
                "quality": "❌ ERROR",
                "duration": 0
            })
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY")
    print("=" * 60)
    
    good_answers = sum(1 for r in results if r['quality'] == "✅ GOOD")
    no_context = sum(1 for r in results if r['quality'] == "⚠️  NO_CONTEXT")
    poor_answers = sum(1 for r in results if r['quality'] == "❌ POOR")
    errors = sum(1 for r in results if r['quality'] == "❌ ERROR")
    
    total = len(results)
    avg_time = sum(r['duration'] for r in results) / total if total > 0 else 0
    
    print(f"Total questions tested: {total}")
    print(f"Good answers: {good_answers} ({good_answers/total*100:.1f}%)")
    print(f"No context available: {no_context} ({no_context/total*100:.1f}%)")
    print(f"Poor answers: {poor_answers} ({poor_answers/total*100:.1f}%)")
    print(f"Errors: {errors} ({errors/total*100:.1f}%)")
    print(f"Average response time: {avg_time:.2f}s")
    
    success_rate = (good_answers + no_context) / total * 100 if total > 0 else 0
    print(f"\n🎯 Success rate: {success_rate:.1f}%")
    
    if success_rate >= 80:
        print("✅ System is working well!")
    elif success_rate >= 60:
        print("⚠️  System has some issues but is usable")
    else:
        print("❌ System needs improvement")
    
    return results

if __name__ == "__main__":
    test_recommended_questions()