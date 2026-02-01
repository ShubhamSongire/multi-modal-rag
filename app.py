"""
Streamlit UI for Hybrid RAG System
Interactive web interface for querying the RAG system
"""
import streamlit as st
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

import config
from hybrid_rag import HybridRAG


# Page configuration
st.set_page_config(
    page_title="Hybrid RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .source-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_rag_system():
    """Load RAG system (cached)"""
    with st.spinner("Loading RAG system... This may take a minute..."):
        rag = HybridRAG(load_existing=True)
    return rag


def format_time(seconds):
    """Format time in seconds"""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    else:
        return f"{seconds:.2f}s"


def display_retrieved_chunks(results, retrieval_data):
    """Display retrieved chunks with details"""
    st.subheader("📚 Retrieved Chunks")
    
    # Create tabs for different retrieval methods
    tab1, tab2, tab3 = st.tabs(["🔀 Hybrid (RRF)", "🧠 Dense", "🔤 Sparse"])
    
    with tab1:
        st.markdown("**Top chunks after Reciprocal Rank Fusion:**")
        for i, (chunk, score) in enumerate(results['rrf_results'], 1):
            with st.expander(f"Rank {i} - {chunk['article_title']} (Score: {score:.4f})"):
                st.markdown(f"**Source:** [{chunk['article_title']}]({chunk['article_url']})")
                st.markdown(f"**RRF Score:** {score:.4f}")
                st.markdown(f"**Chunk {chunk['chunk_index']+1}/{chunk['total_chunks']}**")
                st.text_area("Content", chunk['text'], height=150, key=f"rrf_{i}")
    
    with tab2:
        st.markdown("**Dense retrieval results (semantic similarity):**")
        for i, (chunk, score) in enumerate(results['dense_results'][:5], 1):
            with st.expander(f"Rank {i} - {chunk['article_title']} (Score: {score:.4f})"):
                st.markdown(f"**Source:** [{chunk['article_title']}]({chunk['article_url']})")
                st.markdown(f"**Similarity Score:** {score:.4f}")
                st.text_area("Content", chunk['text'][:300] + "...", height=100, key=f"dense_{i}")
    
    with tab3:
        st.markdown("**Sparse retrieval results (BM25):**")
        for i, (chunk, score) in enumerate(results['sparse_results'][:5], 1):
            with st.expander(f"Rank {i} - {chunk['article_title']} (Score: {score:.4f})"):
                st.markdown(f"**Source:** [{chunk['article_title']}]({chunk['article_url']})")
                st.markdown(f"**BM25 Score:** {score:.4f}")
                st.text_area("Content", chunk['text'][:300] + "...", height=100, key=f"sparse_{i}")


def display_timing_chart(timing):
    """Display timing breakdown chart"""
    # Create timing data
    timing_data = {
        'Component': ['Dense Retrieval', 'Sparse Retrieval', 'RRF Fusion'],
        'Time (s)': [timing['dense'], timing['sparse'], timing['rrf']]
    }
    
    df = pd.DataFrame(timing_data)
    
    # Create bar chart
    fig = px.bar(
        df,
        x='Component',
        y='Time (s)',
        title='Retrieval Time Breakdown',
        color='Component',
        color_discrete_sequence=['#1f77b4', '#ff7f0e', '#2ca02c']
    )
    
    fig.update_layout(showlegend=False, height=300)
    st.plotly_chart(fig, use_container_width=True)


def display_score_comparison(results):
    """Display score comparison across methods"""
    # Prepare data
    methods = []
    ranks = []
    scores = []
    
    for i, (chunk, score) in enumerate(results['dense_results'][:5], 1):
        methods.append('Dense')
        ranks.append(i)
        scores.append(score)
    
    for i, (chunk, score) in enumerate(results['sparse_results'][:5], 1):
        methods.append('Sparse')
        ranks.append(i)
        scores.append(score)
    
    for i, (chunk, score) in enumerate(results['rrf_results'][:5], 1):
        methods.append('RRF')
        ranks.append(i)
        scores.append(score)
    
    df = pd.DataFrame({
        'Method': methods,
        'Rank': ranks,
        'Score': scores
    })
    
    # Create line chart
    fig = px.line(
        df,
        x='Rank',
        y='Score',
        color='Method',
        title='Score Comparison Across Methods',
        markers=True
    )
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)


def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<div class="main-header">🔍 Hybrid RAG System</div>', unsafe_allow_html=True)
    st.markdown("**Combining Dense Vector Retrieval, BM25, and Reciprocal Rank Fusion**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("Retrieval Settings")
        dense_k = st.slider("Dense Top-K", 1, 20, config.DENSE_TOP_K)
        sparse_k = st.slider("Sparse Top-K", 1, 20, config.SPARSE_TOP_K)
        rrf_n = st.slider("Final Chunks (RRF)", 1, 10, config.RRF_TOP_N)
        
        st.subheader("Generation Settings")
        temperature = st.slider("Temperature", 0.0, 1.0, config.LLM_TEMPERATURE)
        max_tokens = st.slider("Max Tokens", 50, 512, config.MAX_NEW_TOKENS)
        
        st.subheader("System Info")
        st.info(f"""
        **Dense Model:** {config.DENSE_MODEL_NAME.split('/')[-1]}
        
        **LLM:** {config.LLM_MODEL_NAME.split('/')[-1]}
        
        **RRF Constant:** {config.RRF_K}
        """)
        
        # Load system button
        if st.button("🔄 Reload System", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    
    # Load RAG system
    try:
        rag_system = load_rag_system()
        st.success("✅ RAG System Loaded Successfully")
    except Exception as e:
        st.error(f"❌ Error loading RAG system: {e}")
        st.stop()
    
    # Main query interface
    st.header("💬 Ask a Question")
    
    # Example questions based on available dataset
    example_questions = [
        "Who is Stephen Hawking?",
        "What is Monte Carlo tree search?", 
        "What is Harry Boye Karlsen?",
        "Tell me about Hair museum?",
        "What is Minimal model program?",
        "Who is J. I. Packer?",
        "Tell me about physics",
        "What is a museum?",
        "Who are notable scientists?",
        "What is mathematics?",
        "Tell me about Norway"
    ]
    
    selected_example = st.selectbox(
        "Or select an example question:",
        [""] + example_questions
    )
    
    # Query input
    query = st.text_area(
        "Enter your question:",
        value=selected_example if selected_example else "",
        height=100,
        placeholder="Type your question here..."
    )
    
    # Search button
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    # Process query
    if search_button and query:
        with st.spinner("🔄 Processing your question..."):
            start_time = time.time()
            
            # Update config with user settings
            config.DENSE_TOP_K = dense_k
            config.SPARSE_TOP_K = sparse_k
            config.RRF_TOP_N = rrf_n
            config.LLM_TEMPERATURE = temperature
            config.MAX_NEW_TOKENS = max_tokens
            
            try:
                # Run query
                result = rag_system.query(query)
                total_time = time.time() - start_time
                
                # Display results
                st.markdown("---")
                
                # Answer section
                st.header("💡 Answer")
                st.markdown(f"<div class='source-box'>{result['answer']}</div>", 
                           unsafe_allow_html=True)
                
                # Metrics
                st.header("📊 Metrics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Total Time",
                        format_time(total_time),
                        help="Total processing time"
                    )
                
                with col2:
                    st.metric(
                        "Dense Time",
                        format_time(result['retrieval']['timing']['dense']),
                        help="Dense retrieval time"
                    )
                
                with col3:
                    st.metric(
                        "Sparse Time",
                        format_time(result['retrieval']['timing']['sparse']),
                        help="Sparse retrieval time"
                    )
                
                with col4:
                    st.metric(
                        "Generation Time",
                        format_time(result['generation']['generation_time']),
                        help="Answer generation time"
                    )
                
                # Visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    display_timing_chart(result['retrieval']['timing'])
                
                with col2:
                    display_score_comparison(result['retrieval'])
                
                # Retrieved chunks
                st.markdown("---")
                display_retrieved_chunks(
                    result['retrieval'],
                    result
                )
                
                # Top sources summary
                st.header("📑 Top Sources")
                
                unique_sources = {}
                for chunk, score in result['retrieval']['rrf_results']:
                    url = chunk['article_url']
                    if url not in unique_sources:
                        unique_sources[url] = {
                            'title': chunk['article_title'],
                            'url': url,
                            'score': score
                        }
                
                for i, source in enumerate(unique_sources.values(), 1):
                    st.markdown(
                        f"{i}. [{source['title']}]({source['url']}) - Score: {source['score']:.4f}"
                    )
                
            except Exception as e:
                st.error(f"❌ Error processing query: {e}")
                st.exception(e)
    
    elif search_button:
        st.warning("⚠️ Please enter a question")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Hybrid RAG System** | Dense (Sentence Transformers) + Sparse (BM25) + RRF | "
        f"Powered by {config.LLM_MODEL_NAME}"
    )


if __name__ == "__main__":
    main()
