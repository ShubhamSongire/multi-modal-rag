"""
Quick test script to verify system setup
"""
import sys
from pathlib import Path

def check_dependencies():
    """Check if all required packages are installed"""
    print("Checking dependencies...\n")
    
    required_packages = [
        'sentence_transformers',
        'faiss',
        'rank_bm25',
        'transformers',
        'torch',
        'wikipediaapi',
        'bs4',
        'nltk',
        'rouge_score',
        'bert_score',
        'sklearn',
        'pandas',
        'numpy',
        'streamlit',
        'matplotlib',
        'seaborn',
        'plotly',
        'loguru',
        'tqdm'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstall missing packages with:")
        print("pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies installed!")
        return True


def check_directory_structure():
    """Check if required directories exist"""
    print("\nChecking directory structure...\n")
    
    required_dirs = [
        'data',
        'models',
        'results',
        'cache'
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ - MISSING (will be created automatically)")
            all_exist = False
    
    return all_exist


def check_gpu():
    """Check GPU availability"""
    print("\nChecking GPU availability...\n")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠️  No GPU available - will use CPU (slower)")
            return False
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")
        return False


def test_imports():
    """Test importing main modules"""
    print("\nTesting module imports...\n")
    
    modules = [
        'config',
        'data_collection',
        'preprocessing',
        'dense_retrieval',
        'sparse_retrieval',
        'hybrid_rag',
        'question_generation',
        'evaluation_metrics',
        'evaluation_pipeline'
    ]
    
    all_ok = True
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}.py")
        except Exception as e:
            print(f"✗ {module}.py - ERROR: {e}")
            all_ok = False
    
    return all_ok


def main():
    """Run all tests"""
    print("=" * 60)
    print("HYBRID RAG SYSTEM - SETUP VERIFICATION")
    print("=" * 60)
    print()
    
    # Run checks
    deps_ok = check_dependencies()
    dirs_ok = check_directory_structure()
    gpu_ok = check_gpu()
    imports_ok = test_imports()
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if deps_ok and imports_ok:
        print("✅ System is ready!")
        print("\nNext steps:")
        print("1. Run data collection: python main.py --step collect")
        print("2. Or run complete pipeline: python main.py --step all")
        print("3. Launch UI: streamlit run app.py")
    else:
        print("❌ Setup incomplete")
        if not deps_ok:
            print("   - Install missing dependencies")
        if not imports_ok:
            print("   - Fix module import errors")
    
    if not gpu_ok:
        print("\n⚠️  Note: Running on CPU - expect slower performance")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
