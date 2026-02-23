# Vector RAG System

A production-ready Vector Retrieval-Augmented Generation (RAG) system with semantic search capabilities, real-time performance monitoring, and a user-friendly web interface. This system leverages advanced embedding models and vector databases to provide fast, accurate document retrieval and generation.

## 🚀 Features

- **Semantic Search**: Utilizes Sentence Transformers for high-quality text embeddings and FAISS for efficient vector similarity search
- **Multiple Interfaces**: Command-line tools and a Streamlit web UI for different use cases
- **Document Support**: Handles .txt, .pdf, .docx, and .doc files with intelligent text extraction
- **Advanced Chunking**: Smart text segmentation with quality filters and overlap for optimal context preservation
- **Performance Monitoring**: Real-time metrics, benchmarking, and analytics
- **Scalable Architecture**: Designed for horizontal and vertical scaling

## 🏗️ Architecture

The system consists of several components:

- **Simple RAG**: Basic implementation for quick setup and testing
- **Advanced RAG**: Enhanced version with improved chunking and processing
- **Vector RAG CLI**: Command-line interface for vector-based operations
- **RAG CLI**: General command-line tool for document processing
- **Streamlit UI**: Web interface for upload, search, and management

### Data Flow
```
Document Upload → Text Extraction → Smart Chunking → 
Embedding Generation → FAISS Index → Semantic Search → 
Response Generation → UI Display
```

## 📋 Requirements

- Python 3.9+
- Compatible with macOS, Linux, and Windows

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Vidhi1290/RAG.git
   cd RAG
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Command-Line Interface

#### Basic RAG Operations
```bash
# Process documents and create search index
python rag_cli.py process --input-dir ./documents --output-dir ./index

# Search documents
python rag_cli.py search --query "your search query" --index-dir ./index
```

#### Vector RAG Operations
```bash
# Build vector index
python vector_rag_cli.py build --documents ./docs --output ./vector_index

# Query with vector search
python vector_rag_cli.py query --index ./vector_index --query "semantic search query"
```

### Web Interface (Streamlit)

1. Launch the Streamlit app:
   ```bash
   streamlit run streamlit_rag_ui.py
   ```

2. Open your browser to `http://localhost:8501`

3. Use the interface to:
   - Upload documents (.txt, .pdf, .docx, .doc)
   - Perform semantic searches
   - View system statistics and benchmarks
   - Manage your document collection

### Python API

#### Simple RAG
```python
from simple_rag import SimpleRAG

rag = SimpleRAG()
rag.add_document("path/to/document.txt")
results = rag.search("your query")
```

#### Advanced RAG
```python
from advanced_rag import AdvancedRAG

rag = AdvancedRAG()
rag.process_documents(["doc1.txt", "doc2.pdf"])
results = rag.semantic_search("complex query", top_k=5)
```

## 🔧 Configuration

The system supports various configuration options:

- **Embedding Models**: Choose from multiple Sentence Transformer models
- **Chunking Parameters**: Adjust chunk size, overlap, and quality filters
- **Search Parameters**: Configure top-k results and similarity thresholds

See `TECHNICAL_SPECIFICATIONS.md` for detailed configuration options.

## 📊 Performance

- **Retrieval Time**: Sub-millisecond to millisecond responses
- **Memory Usage**: ~1.5KB per document + 500MB base system
- **Storage**: ~3.2KB per document total

## 🧪 Benchmarking

Run performance benchmarks:
```bash
python vector_rag_cli.py benchmark --index ./vector_index --queries ./test_queries.json
```

## 📖 Documentation

- [Technical Specifications](TECHNICAL_SPECIFICATIONS.md) - Detailed system architecture and specifications

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Sentence Transformers for embedding models
- FAISS for vector similarity search
- Streamlit for the web interface framework

## 📞 Support

For support and questions, please open an issue on GitHub.
