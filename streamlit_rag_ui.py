import streamlit as st
import time
import json
from pathlib import Path
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vector_rag_cli import VectorRAGCLI

# Streamlit page configuration
st.set_page_config(
    page_title="Vector RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .search-result {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #28a745;
    }
    .upload-section {
        background-color: #e3f2fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'storage_dir' not in st.session_state:
    st.session_state.storage_dir = "./vector_rag_storage"
if 'model_name' not in st.session_state:
    st.session_state.model_name = "all-MiniLM-L6-v2"

def initialize_rag():
    """Initialize RAG system with selected settings"""
    if st.session_state.rag_system is None:
        with st.spinner("Loading Vector RAG System..."):
            st.session_state.rag_system = VectorRAGCLI(
                model_name=st.session_state.model_name,
                storage_dir=st.session_state.storage_dir
            )
    return st.session_state.rag_system

def format_time(milliseconds):
    """Format time display"""
    if milliseconds < 1:
        return f"{milliseconds*1000:.2f}μs"
    elif milliseconds < 1000:
        return f"{milliseconds:.2f}ms"
    else:
        return f"{milliseconds/1000:.2f}s"

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Vector RAG System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Initialize RAG system first
    rag = initialize_rag()
    
    # Show current system status at the top
    if len(rag.documents) > 0:
        st.success(f"📚 System loaded with {len(rag.documents)} documents")
    else:
        st.warning("⚠️ No documents in system. Please upload some documents first.")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        model_options = [
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2", 
            "multi-qa-mpnet-base-dot-v1"
        ]
        selected_model = st.selectbox(
            "Embedding Model",
            model_options,
            index=0,
            help="Choose the sentence transformer model for embeddings"
        )
        st.session_state.model_name = selected_model
        
        # Storage directory
        storage_dir = st.text_input(
            "Storage Directory",
            value=st.session_state.storage_dir,
            help="Directory to store vector index and documents"
        )
        st.session_state.storage_dir = storage_dir
        
        # Initialize button
        if st.button("🚀 Initialize System", type="primary"):
            st.session_state.rag_system = None
            initialize_rag()
            st.success("RAG System initialized!")
            st.rerun()
    
    # Initialize RAG system
    rag = initialize_rag()
    
    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📤 Upload", "🔍 Search", "📊 Statistics", "🚀 Benchmark", "📚 Documents"])
    
    with tab1:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.header("📤 Upload Documents")
        
        # Show current document count prominently
        if len(rag.documents) > 0:
            st.success(f"📚 **Current System:** {len(rag.documents)} documents loaded from vector database")
            st.info("💡 **New documents will be ADDED to the existing collection** - they won't replace current documents")
            
            # Show current sources
            source_counts = {}
            for doc in rag.documents:
                source = doc['source']
                source_counts[source] = source_counts.get(source, 0) + 1
            
            st.subheader("📂 Current Document Sources:")
            for source, count in source_counts.items():
                st.write(f"• **{source}**: {count} documents")
        else:
            st.warning("⚠️ No documents in system. Upload some documents to get started!")
        
        st.markdown("---")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # File upload
            uploaded_file = st.file_uploader(
                "Choose a file",
                type=['txt', 'pdf', 'docx'],
                help="Supported formats: TXT, PDF, DOCX"
            )
            
            # Text input
            st.subheader("Or paste text directly:")
            text_input = st.text_area(
                "Enter your text:",
                height=150,
                help="Direct text input for quick testing"
            )
            
            # Source identifier
            source_input = st.text_input(
                "Source identifier (optional):",
                value="manual_upload",
                help="Label for this document source"
            )
        
        with col2:
            st.subheader("📋 Upload Info")
            st.info("""
            **Supported Formats:**
            - 📄 .txt files
            - 📋 .pdf files  
            - 📝 .docx files
            
            **Processing:**
            - Text chunking (500 chars)
            - Vector embeddings
            - FAISS indexing
            """)
        
        # Upload button
        if st.button("📤 Upload Document", type="primary"):
            if uploaded_file is not None:
                # Save uploaded file temporarily
                temp_path = Path(f"temp_{uploaded_file.name}")
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        documents = rag.load_text_file(str(temp_path))
                        rag.add_documents(documents, source=f"upload:{uploaded_file.name}")
                    
                    # Clean up temp file
                    temp_path.unlink()
                    
                    st.success(f"✅ Successfully uploaded {len(documents)} chunks from {uploaded_file.name}")
                    st.info(f"📚 Total documents in system: {len(rag.documents)}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error uploading file: {e}")
                    if temp_path.exists():
                        temp_path.unlink()
            
            elif text_input.strip():
                try:
                    with st.spinner("Processing text..."):
                        rag.add_documents([text_input], source=source_input)
                    
                    st.success(f"✅ Successfully uploaded text from {source_input}")
                    st.info(f"📚 Total documents in system: {len(rag.documents)}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error uploading text: {e}")
            
            else:
                st.warning("⚠️ Please upload a file or enter text")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        st.header("🔍 Search Documents")
        
        # Search interface
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input(
                "Enter your search query:",
                placeholder="What is vector search?",
                help="Search for information using semantic similarity"
            )
        
        with col2:
            top_k = st.number_input(
                "Results",
                min_value=1,
                max_value=10,
                value=3,
                help="Number of documents to retrieve"
            )
        
        if st.button("🔍 Search", type="primary"):
            if query.strip():
                if len(rag.documents) == 0:
                    st.warning("⚠️ No documents in the system. Please upload some documents first.")
                else:
                    with st.spinner("Searching..."):
                        start_time = time.time()
                        result = rag.query(query, top_k)
                        end_time = time.time()
                    
                    # Display results
                    st.markdown("---")
                    
                    # Search metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("⏱️ Retrieval Time", format_time(result['retrieval_time_ms']))
                    with col2:
                        st.metric("📄 Documents Found", len(result['retrieved_docs']))
                    with col3:
                        st.metric("🧠 Embedding Dim", result['embedding_dimension'])
                    with col4:
                        st.metric("📊 Total Docs", result['total_documents'])
                    
                    # Response
                    st.subheader("💬 Response")
                    st.write(result['response'])
                    
                    # Retrieved documents
                    st.subheader("📊 Retrieved Documents")
                    for i, (doc, score) in enumerate(zip(result['retrieved_docs'], result['scores'])):
                        with st.expander(f"Document {i+1} - Score: {score:.3f} - Source: {doc['source']}"):
                            st.write(doc['text'])
            
            else:
                st.warning("⚠️ Please enter a search query")
    
    with tab3:
        st.header("📊 System Statistics")
        
        stats = rag.get_stats()
        
        # Display statistics in columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("📈 Document Statistics")
            st.metric("📄 Total Documents", stats['total_documents'])
            st.metric("🧠 Embedding Dimension", stats['embedding_dimension'])
            st.metric("🔍 Total Retrievals", stats['total_retrievals'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("⚡ Performance")
            st.metric("⏱️ Avg Retrieval Time", format_time(stats['avg_retrieval_time_ms']))
            st.metric("🤖 Model", stats['model_name'].split('/')[-1])
            st.metric("🗄️ Index Type", stats['index_type'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Additional info
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💾 Storage Information")
            st.code(f"""
Storage Directory: {stats['storage_dir']}
Index Size: {stats['index_size']} vectors
Embedding Model: {stats['model_name']}
            """)
        
        with col2:
            st.subheader("🔧 System Configuration")
            st.code(f"""
Vector Database: FAISS
Similarity Metric: Cosine
Chunk Size: 500 characters
Supported Formats: TXT, PDF, DOCX
            """)
    
    with tab4:
        st.header("🚀 Performance Benchmark")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Benchmark queries
            default_queries = "What is RAG?,How does the system work?,What are embeddings?,Why is benchmarking important?"
            queries = st.text_area(
                "Benchmark queries (comma-separated):",
                value=default_queries,
                height=100,
                help="Enter queries separated by commas"
            )
        
        with col2:
            iterations = st.number_input(
                "Iterations per query:",
                min_value=1,
                max_value=20,
                value=5,
                help="Number of times to run each query"
            )
        
        if st.button("🚀 Run Benchmark", type="primary"):
            if len(rag.documents) == 0:
                st.warning("⚠️ No documents in the system. Please upload some documents first.")
            else:
                query_list = [q.strip() for q in queries.split(',') if q.strip()]
                
                with st.spinner("Running benchmark..."):
                    results = rag.benchmark_retrieval(query_list, iterations)
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Benchmark Results")
                
                # Overall metrics
                overall = results['overall']
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("📈 Avg Time", format_time(overall['avg_time_ms']))
                with col2:
                    st.metric("⚡ Min Time", format_time(overall['min_time_ms']))
                with col3:
                    st.metric("🐌 Max Time", format_time(overall['max_time_ms']))
                with col4:
                    st.metric("📊 Std Dev", format_time(overall['std_time_ms']))
                
                # Query-wise results
                st.subheader("🔍 Query Performance")
                for query, stats in results.items():
                    if query != "overall":
                        with st.expander(f"{query}"):
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Average", format_time(stats['avg_time_ms']))
                            with col2:
                                st.metric("Min", format_time(stats['min_time_ms']))
                            with col3:
                                st.metric("Max", format_time(stats['max_time_ms']))
                
                # Save results
                if st.button("💾 Save Results"):
                    rag.save_benchmark_results(results, "streamlit_benchmark.json")
                    st.success("✅ Benchmark results saved!")
    
    with tab5:
        st.header("📚 Document Management")
        
        # Show document count and sources
        st.subheader("📊 Document Overview")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("📄 Total Documents", len(rag.documents))
            st.metric("🧠 Embedding Dimension", rag.embeddings.shape[1] if rag.embeddings is not None else 0)
        
        with col2:
            # Count documents by source
            source_counts = {}
            for doc in rag.documents:
                source = doc['source']
                source_counts[source] = source_counts.get(source, 0) + 1
            
            st.metric("📂 Unique Sources", len(source_counts))
            st.metric("📈 Largest Source", max(source_counts.values()) if source_counts else 0)
        
        # Show documents by source
        if source_counts:
            st.subheader("📂 Documents by Source")
            for source, count in source_counts.items():
                st.write(f"• **{source}**: {count} documents")
        
        # Show sample documents
        st.subheader("📄 Sample Documents")
        num_samples = min(5, len(rag.documents))
        if num_samples > 0:
            for i in range(num_samples):
                doc = rag.documents[i]
                with st.expander(f"Document {i+1} - {doc['source']} (ID: {doc['doc_id']})"):
                    st.write(f"**Source:** {doc['source']}")
                    st.write(f"**Added:** {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(doc['added_time']))}")
                    st.write(f"**Preview:** {doc['text'][:200]}...")
                    st.write(f"**Full Text:**")
                    st.text_area("", doc['text'], height=150, key=f"doc_{i}", disabled=True)
        else:
            st.info("📝 No documents to display. Upload some documents first!")

if __name__ == "__main__":
    main()
