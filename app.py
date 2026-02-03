"""
Streamlit Web Interface for RAG System
User-friendly UI for document upload and question answering
"""

import streamlit as st
import os
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.rag_engine import RAGEngine


# Page configuration
st.set_page_config(
    page_title="ENDEE RAG System",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stat-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .context-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    if 'rag_engine' not in st.session_state:
        st.session_state.rag_engine = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = []
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []


def initialize_rag_engine():
    """Initialize or get existing RAG engine"""
    if st.session_state.rag_engine is None:
        with st.spinner("🚀 Initializing RAG Engine with ENDEE..."):
            try:
                st.session_state.rag_engine = RAGEngine(
                    embedding_model="all-MiniLM-L6-v2",
                    chunk_size=1000,  # Optimized for better context
                    chunk_overlap=200  # Optimized overlap
                )
                st.success("✅ RAG Engine initialized with ENDEE vector database!")
            except Exception as e:
                st.error(f"❌ Error initializing RAG engine: {str(e)}")
                return None
    
    return st.session_state.rag_engine


def main():
    """Main application"""
    
    # Initialize session state
    init_session_state()
    
    # Header
    st.markdown('<div class="main-header">🔍 ENDEE RAG System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">AI-Powered Document Question Answering with Vector Search</div>',
        unsafe_allow_html=True
    )
    
    # Initialize RAG engine
    rag_engine = initialize_rag_engine()
    
    if rag_engine is None:
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Document Management")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF or TXT)",
            type=['pdf', 'txt'],
            accept_multiple_files=True,
            help="Upload one or more documents to query"
        )
        
        # Process uploaded files
        if uploaded_files:
            if st.button("📥 Ingest Documents", type="primary"):
                progress_bar = st.progress(0)
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    # Save file temporarily
                    upload_dir = Path("data/uploads")
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    file_path = upload_dir / uploaded_file.name
                    
                    with open(file_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Ingest document
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        try:
                            num_chunks = rag_engine.ingest_document(str(file_path))
                            st.session_state.documents_loaded.append({
                                'name': uploaded_file.name,
                                'chunks': num_chunks
                            })
                            st.success(f"✅ {uploaded_file.name}: {num_chunks} chunks")
                        except Exception as e:
                            st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
                    
                    # Update progress
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                st.balloons()
        
        # Display loaded documents
        if st.session_state.documents_loaded:
            st.markdown("---")
            st.subheader("📚 Loaded Documents")
            for doc in st.session_state.documents_loaded:
                st.markdown(f"- **{doc['name']}** ({doc['chunks']} chunks)")
        
        # Vector store statistics
        st.markdown("---")
        st.subheader("📊 ENDEE Vector Store Stats")
        stats = rag_engine.get_store_stats()
        
        st.markdown(f"""
        <div class="stat-box">
        <strong>Total Vectors:</strong> {stats['total_vectors']}<br>
        <strong>Dimension:</strong> {stats['dimension']}<br>
        <strong>Storage:</strong> {stats['storage_size_mb']:.2f} MB
        </div>
        """, unsafe_allow_html=True)
        
        # Clear store button
        if st.button("🗑️ Clear Vector Store"):
            if st.session_state.documents_loaded:
                rag_engine.clear_store()
                st.session_state.documents_loaded = []
                st.session_state.chat_history = []
                st.success("✅ Vector store cleared!")
                st.rerun()
    
    # Main content area
    st.markdown("---")
    
    # Check if documents are loaded
    if not st.session_state.documents_loaded:
        st.info("👈 Please upload and ingest documents using the sidebar to get started!")
        
        # Show example
        with st.expander("📖 How to use this system"):
            st.markdown("""
            ### Steps to use the RAG system:
            
            1. **Upload Documents**: Use the sidebar to upload PDF or TXT files
            2. **Ingest**: Click "Ingest Documents" to process and store in ENDEE
            3. **Ask Questions**: Type your questions in the input box below
            4. **Get Answers**: Receive answers grounded in your uploaded documents
            
            ### How it works:
            
            - **Document Processing**: Documents are split into chunks with overlap
            - **Embedding Generation**: Each chunk is converted to a vector embedding
            - **ENDEE Storage**: Embeddings are stored in ENDEE vector database
            - **Semantic Search**: Your questions are matched against stored vectors
            - **Answer Generation**: Most relevant contexts are used to answer
            """)
    
    else:
        # Question input
        st.subheader("💬 Ask a Question")
        
        col1, col2 = st.columns([4, 1])
        
        with col1:
            question = st.text_input(
                "Enter your question:",
                placeholder="What is this document about?",
                label_visibility="collapsed"
            )
        
        with col2:
            top_k = st.number_input(
                "Top K",
                min_value=1,
                max_value=20,
                value=10,  # Optimized default for better coverage
                help="Number of most relevant chunks to retrieve"
            )
        
        # Ask button
        if st.button("🔍 Search & Answer", type="primary") and question:
            with st.spinner("🤔 Searching ENDEE and generating answer..."):
                try:
                    # Query the RAG system
                    result = rag_engine.generate_answer(
                        question=question,
                        top_k=top_k,
                        use_llm=False  # Set to True if OpenAI API key is available
                    )
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'question': question,
                        'answer': result['answer'],
                        'sources': result['sources'],
                        'contexts': result['contexts']
                    })
                    
                    # Display answer
                    st.markdown("### 🎯 Answer")
                    st.markdown(result['answer'])
                    
                    # Display sources
                    st.markdown("### 📄 Sources")
                    st.write(", ".join(result['sources']))
                    
                    # Display retrieved contexts
                    with st.expander("📑 Retrieved Contexts (from ENDEE)"):
                        for idx, context in enumerate(result['contexts'], 1):
                            st.markdown(f"""
                            <div class="context-box">
                            <strong>Context {idx}:</strong><br>
                            {context[:500]}...
                            </div>
                            """, unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        # Display chat history
        if st.session_state.chat_history:
            st.markdown("---")
            st.subheader("📜 Chat History")
            
            for idx, chat in enumerate(reversed(st.session_state.chat_history), 1):
                with st.expander(f"Q{len(st.session_state.chat_history) - idx + 1}: {chat['question'][:80]}..."):
                    st.markdown(f"**Question:** {chat['question']}")
                    st.markdown(f"**Answer:** {chat['answer']}")
                    st.markdown(f"**Sources:** {', '.join(chat['sources'])}")


if __name__ == "__main__":
    main()
