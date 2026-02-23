import time
import os
import json
import click
from typing import List, Dict, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from pathlib import Path
import pickle

class VectorRAGCLI:
    def __init__(self, model_name="all-MiniLM-L6-v2", storage_dir="./vector_rag_storage"):
        """Initialize RAG system with sentence transformers and FAISS"""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.embeddings = None
        self.retrieval_times = []
        self.metadata_file = self.storage_dir / "metadata.json"
        self.index_file = self.storage_dir / "faiss_index.bin"
        self.docs_file = self.storage_dir / "documents.pkl"
        self.embeddings_file = self.storage_dir / "embeddings.pkl"
        
        # Load existing data if available
        self._load_existing()
        
    def _load_existing(self):
        """Load existing index, documents, and embeddings"""
        if self.index_file.exists() and self.docs_file.exists() and self.embeddings_file.exists():
            print("Loading existing FAISS index, documents, and embeddings...")
            self.index = faiss.read_index(str(self.index_file))
            with open(self.docs_file, 'rb') as f:
                self.documents = pickle.load(f)
            with open(self.embeddings_file, 'rb') as f:
                self.embeddings = pickle.load(f)
            
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    metadata = json.load(f)
                    self.retrieval_times = metadata.get('retrieval_times', [])
            
            print(f"Loaded {len(self.documents)} documents with {self.embeddings.shape[1]}D embeddings")
    
    def _save_data(self):
        """Save index, documents, and embeddings"""
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_file))
            with open(self.docs_file, 'wb') as f:
                pickle.dump(self.documents, f)
            with open(self.embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            
            metadata = {
                'retrieval_times': self.retrieval_times,
                'model_name': self.model._modules['0'].auto_model.name_or_path,
                'num_documents': len(self.documents),
                'embedding_dim': self.embeddings.shape[1] if self.embeddings is not None else 0,
                'index_type': 'FAISS_IndexFlatIP'
            }
            with open(self.metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
    
    def add_documents(self, texts: List[str], source: str = "unknown") -> None:
        """Add documents to the RAG system"""
        print(f"Adding {len(texts)} documents from {source}...")
        
        # Add source info to documents
        for i, text in enumerate(texts):
            self.documents.append({
                'text': text,
                'source': source,
                'doc_id': len(self.documents) + i,
                'added_time': time.time()
            })
        
        # Generate embeddings
        start_time = time.time()
        new_embeddings = self.model.encode(texts, show_progress_bar=True)
        embedding_time = time.time() - start_time
        
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
        
        # Create/update FAISS index
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        # Normalize embeddings for cosine similarity
        normalized_embeddings = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.index.add(normalized_embeddings)
        
        # Save data
        self._save_data()
        
        print(f"Embedding time: {embedding_time:.4f}s for {len(texts)} documents")
        print(f"Embedding dimension: {self.embeddings.shape[1]}")
        print(f"Total documents: {len(self.documents)}")
    
    def load_text_file(self, file_path: str) -> List[str]:
        """Load and chunk text file (supports txt, pdf, docx)"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"Loading file: {file_path}")
        text = ""
        
        # Handle different file formats
        if file_path.suffix.lower() == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        
        elif file_path.suffix.lower() == '.pdf':
            text = self._extract_pdf_text(file_path)
        
        elif file_path.suffix.lower() in ['.docx', '.doc']:
            text = self._extract_docx_text(file_path)
        
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}. Supported formats: .txt, .pdf, .docx, .doc")
        
        # Enhanced chunking strategy
        chunks = []
        
        # First, try to split by double newlines (paragraphs)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # If we have very few paragraphs, try other splitting methods
        if len(paragraphs) <= 3:
            # Try splitting by single newlines
            lines = [l.strip() for l in text.split('\n') if l.strip()]
            if len(lines) > len(paragraphs):
                paragraphs = lines
        
        # Process paragraphs into chunks
        for para in paragraphs:
            if len(para) > 800:
                # Split long paragraphs into smaller chunks
                sentences = [s.strip() for s in para.split('.') if s.strip()]
                current_chunk = ""
                
                for sentence in sentences:
                    if len(current_chunk + sentence) <= 500:
                        current_chunk += sentence + ". "
                    else:
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence + ". "
                
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
            else:
                chunks.append(para)
        
        # Filter chunks by minimum length and quality
        filtered_chunks = []
        for chunk in chunks:
            if len(chunk) >= 50:  # Minimum 50 characters
                # Remove very repetitive content
                words = chunk.split()
                unique_words = set(words)
                if len(unique_words) / len(words) > 0.3:  # At least 30% unique words
                    filtered_chunks.append(chunk)
        
        # If no good chunks, create a fallback
        if not filtered_chunks and text.strip():
            # Create overlapping chunks of the full text
            chunk_size = 500
            overlap = 100
            for i in range(0, len(text), chunk_size - overlap):
                chunk = text[i:i + chunk_size]
                if len(chunk.strip()) >= 50:
                    filtered_chunks.append(chunk.strip())
        
        print(f"Created {len(filtered_chunks)} chunks from {file_path}")
        return filtered_chunks if filtered_chunks else [text[:500]]
    
    def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF file using PyMuPDF (fitz)"""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(file_path))
            text = ""
            for page_num in range(doc.page_count):
                page = doc.load_page(page_num)
                page_text = page.get_text()
                text += page_text + "\n\n"  # Add spacing between pages
            doc.close()
            return text
        except ImportError:
            # Fallback to PyPDF2
            try:
                import PyPDF2
                with open(file_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page in reader.pages:
                        page_text = page.extract_text()
                        text += page_text + "\n\n"  # Add spacing between pages
                return text
            except ImportError:
                raise ImportError("Neither PyMuPDF nor PyPDF2 is installed. Install with: pip install PyMuPDF or pip install PyPDF2")
    
    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX file"""
        try:
            import docx
            doc = docx.Document(str(file_path))
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except ImportError:
            raise ImportError("python-docx is not installed. Install with: pip install python-docx")
    
    def retrieve(self, query: str, top_k: int = 3) -> Tuple[List[Dict], List[float], float]:
        """Retrieve most relevant documents with timing"""
        if self.index is None or len(self.documents) == 0:
            return [], [], 0.0
        
        start_time = time.time()
        
        # Generate query embedding
        query_embedding = self.model.encode([query])
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        # Search in FAISS index
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.documents)))
        
        # Get documents and scores
        retrieved_docs = [self.documents[i] for i in indices[0]]
        retrieval_scores = scores[0].tolist()
        
        retrieval_time = time.time() - start_time
        self.retrieval_times.append(retrieval_time)
        
        return retrieved_docs, retrieval_scores, retrieval_time
    
    def generate_response(self, query: str, context: List[Dict]) -> str:
        """Enhanced response generation using retrieved context"""
        if not context:
            return "No relevant information found. Please try uploading more documents or rephrasing your query."
        
        # Extract key information from context
        context_texts = [doc['text'] for doc in context]
        context_sources = [doc['source'] for doc in context]
        
        # Build a more comprehensive response
        if "time" in query.lower() or "benchmark" in query.lower():
            avg_time = np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0
            return f"📊 Performance Metrics:\n• Average retrieval time: {avg_time:.2f}ms\n• Total retrievals: {len(self.retrieval_times)}\n• Documents in index: {len(self.documents)}\n• Using FAISS vector database with {self.embeddings.shape[1]}D embeddings"
        
        elif len(context) >= 3:
            # Multiple relevant documents - synthesize information
            response = f"📚 Found relevant information from {len(context)} documents:\n\n"
            for i, (doc, source) in enumerate(zip(context_texts, context_sources)):
                response += f"**Source {i+1} ({source}):**\n{doc[:300]}...\n\n"
            response += f"💡 This information was retrieved using semantic similarity search with a relevance score of {context[0]['text'][:50]}..."
            return response
        
        elif len(context) == 2:
            # Two relevant documents - compare/contrast
            response = f"📖 Found information from 2 relevant sources:\n\n"
            response += f"**From {context_sources[0]}:**\n{context_texts[0][:400]}...\n\n"
            response += f"**From {context_sources[1]}:**\n{context_texts[1][:400]}...\n\n"
            response += "🔍 These documents provide complementary information on your query."
            return response
        
        else:
            # Single most relevant document
            doc = context[0]
            source = doc['source']
            text = doc['text']
            
            # Extract the most relevant sentences
            sentences = text.split('.')
            relevant_sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
            
            if len(relevant_sentences) > 0:
                # Take the first 3-5 most relevant sentences
                preview = '. '.join(relevant_sentences[:min(5, len(relevant_sentences))])
                if len(preview) < len(text):
                    preview += "..."
                
                response = f"🎯 **Most Relevant Information** from {source}:\n\n"
                response += f"{preview}\n\n"
                response += f"📊 **Retrieval Details:**\n"
                response += f"• Document ID: {doc['doc_id']}\n"
                response += f"• Source: {source}\n"
                response += f"• Added: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(doc['added_time']))}\n"
                response += f"• Total documents in system: {len(self.documents)}"
                
                return response
            else:
                return f"📄 **Document from {source}:**\n\n{text[:500]}..."
    
    def query(self, query: str, top_k: int = 3) -> Dict:
        """Complete RAG query pipeline with benchmarking"""
        # Retrieve documents
        docs, scores, retrieval_time = self.retrieve(query, top_k)
        
        # Generate response
        response = self.generate_response(query, docs)
        
        return {
            "query": query,
            "response": response,
            "retrieved_docs": docs,
            "scores": scores,
            "retrieval_time_ms": retrieval_time * 1000,
            "total_retrievals": len(self.retrieval_times),
            "avg_retrieval_time_ms": np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0,
            "total_documents": len(self.documents),
            "embedding_dimension": self.embeddings.shape[1] if self.embeddings is not None else 0
        }
    
    def benchmark_retrieval(self, queries: List[str], iterations: int = 10) -> Dict:
        """Benchmark retrieval performance"""
        print(f"Benchmarking {len(queries)} queries with {iterations} iterations each...")
        
        all_times = []
        results = {}
        
        for query in queries:
            query_times = []
            for _ in range(iterations):
                _, _, retrieval_time = self.retrieve(query, top_k=3)
                query_times.append(retrieval_time * 1000)
            
            all_times.extend(query_times)
            results[query] = {
                "avg_time_ms": np.mean(query_times),
                "min_time_ms": np.min(query_times),
                "max_time_ms": np.max(query_times),
                "std_time_ms": np.std(query_times)
            }
        
        results["overall"] = {
            "avg_time_ms": np.mean(all_times),
            "min_time_ms": np.min(all_times),
            "max_time_ms": np.max(all_times),
            "std_time_ms": np.std(all_times),
            "total_queries": len(queries) * iterations
        }
        
        return results
    
    def save_benchmark_results(self, results: Dict, filename: str = "benchmark_results.json") -> None:
        """Save benchmark results to file"""
        filepath = self.storage_dir / filename
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Benchmark results saved to {filepath}")
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        return {
            "total_documents": len(self.documents),
            "embedding_dimension": self.embeddings.shape[1] if self.embeddings is not None else 0,
            "total_retrievals": len(self.retrieval_times),
            "avg_retrieval_time_ms": np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0,
            "model_name": self.model._modules['0'].auto_model.name_or_path,
            "index_type": "FAISS_IndexFlatIP",
            "storage_dir": str(self.storage_dir),
            "index_size": self.index.ntotal if self.index else 0
        }

# CLI Interface
@click.group()
def cli():
    """Vector RAG CLI with FAISS and Sentence Transformers"""
    pass

@cli.command()
@click.option('--file', '-f', help='Text file to upload')
@click.option('--text', '-t', help='Direct text input')
@click.option('--source', '-s', default='manual', help='Source identifier')
@click.option('--storage', default='./vector_rag_storage', help='Storage directory')
@click.option('--model', '-m', default='all-MiniLM-L6-v2', help='Embedding model')
def upload(file, text, source, storage, model):
    """Upload documents to the Vector RAG system"""
    rag = VectorRAGCLI(model_name=model, storage_dir=storage)
    
    if file:
        try:
            documents = rag.load_text_file(file)
            rag.add_documents(documents, source=f"file:{file}")
            print(f"✅ Successfully uploaded {len(documents)} chunks from {file}")
        except Exception as e:
            print(f"❌ Error loading file: {e}")
    
    elif text:
        rag.add_documents([text], source=source)
        print(f"✅ Successfully uploaded text from {source}")
    
    else:
        print("❌ Please provide either --file or --text")

@cli.command()
@click.argument('query')
@click.option('--top-k', '-k', default=3, help='Number of documents to retrieve')
@click.option('--storage', default='./vector_rag_storage', help='Storage directory')
@click.option('--model', '-m', default='all-MiniLM-L6-v2', help='Embedding model')
def search(query, top_k, storage, model):
    """Search for information in the Vector RAG system"""
    rag = VectorRAGCLI(model_name=model, storage_dir=storage)
    
    if len(rag.documents) == 0:
        print("❌ No documents in the system. Please upload some documents first.")
        return
    
    result = rag.query(query, top_k)
    
    print(f"\n🔍 Query: {result['query']}")
    print(f"⏱️  Retrieval time: {result['retrieval_time_ms']:.2f}ms")
    print(f"📄 Retrieved {len(result['retrieved_docs'])} documents")
    print(f"🧠 Embedding dimension: {result['embedding_dimension']}")
    print(f"\n💬 Response: {result['response']}")
    
    print(f"\n📊 Retrieved Documents:")
    for i, (doc, score) in enumerate(zip(result['retrieved_docs'], result['scores'])):
        print(f"  {i+1}. [{doc['source']}] (Score: {score:.3f})")
        print(f"     {doc['text'][:150]}...")

@cli.command()
@click.option('--queries', '-q', help='Comma-separated queries for benchmarking')
@click.option('--iterations', '-i', default=5, help='Number of iterations per query')
@click.option('--storage', default='./vector_rag_storage', help='Storage directory')
@click.option('--model', '-m', default='all-MiniLM-L6-v2', help='Embedding model')
def benchmark(queries, iterations, storage, model):
    """Benchmark vector retrieval performance"""
    rag = VectorRAGCLI(model_name=model, storage_dir=storage)
    
    if len(rag.documents) == 0:
        print("❌ No documents in the system. Please upload some documents first.")
        return
    
    if queries:
        query_list = [q.strip() for q in queries.split(',')]
    else:
        query_list = [
            "What is RAG?",
            "How does the system work?",
            "What are embeddings?",
            "Why is benchmarking important?"
        ]
    
    results = rag.benchmark_retrieval(query_list, iterations)
    
    print(f"\n📊 Vector RAG Benchmark Results:")
    print(f"📈 Overall: {results['overall']['avg_time_ms']:.2f}ms ± {results['overall']['std_time_ms']:.2f}ms")
    print(f"🔢 Total queries: {results['overall']['total_queries']}")
    print(f"🧠 Model: {model}")
    
    print(f"\nQuery-wise results:")
    for query, stats in results.items():
        if query != "overall":
            print(f"  {query}: {stats['avg_time_ms']:.2f}ms ± {stats['std_time_ms']:.2f}ms")
    
    rag.save_benchmark_results(results)

@cli.command()
@click.option('--storage', default='./vector_rag_storage', help='Storage directory')
@click.option('--model', '-m', default='all-MiniLM-L6-v2', help='Embedding model')
def stats(storage, model):
    """Show vector RAG system statistics"""
    rag = VectorRAGCLI(model_name=model, storage_dir=storage)
    
    stats = rag.get_stats()
    
    print(f"\n📊 Vector RAG System Statistics:")
    print(f"📄 Total documents: {stats['total_documents']}")
    print(f"🧠 Embedding dimension: {stats['embedding_dimension']}")
    print(f"🔍 Total retrievals: {stats['total_retrievals']}")
    print(f"⏱️  Avg retrieval time: {stats['avg_retrieval_time_ms']:.2f}ms")
    print(f"🤖 Model: {stats['model_name']}")
    print(f"🗄️  Index type: {stats['index_type']}")
    print(f"📈 Index size: {stats['index_size']}")
    print(f"💾 Storage: {stats['storage_dir']}")

@cli.command()
@click.option('--storage', default='./vector_rag_storage', help='Storage directory')
@click.confirmation_option(prompt='Are you sure you want to clear all data?')
def clear(storage):
    """Clear all stored data"""
    import shutil
    storage_path = Path(storage)
    if storage_path.exists():
        shutil.rmtree(storage_path)
        print(f"✅ Cleared all data from {storage}")
    else:
        print(f"ℹ️  No data found at {storage}")

if __name__ == "__main__":
    cli()
