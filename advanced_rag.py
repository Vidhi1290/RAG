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

class AdvancedRAG:
    def __init__(self, model_name="all-MiniLM-L6-v2", storage_dir="./rag_storage"):
        """Initialize RAG system with sentence transformer and FAISS index"""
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
        
        # Load existing data if available
        self._load_existing()
        
    def _load_existing(self):
        """Load existing index and documents"""
        if self.index_file.exists() and self.docs_file.exists():
            print("Loading existing index and documents...")
            self.index = faiss.read_index(str(self.index_file))
            with open(self.docs_file, 'rb') as f:
                self.documents = pickle.load(f)
            
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    metadata = json.load(f)
                    self.retrieval_times = metadata.get('retrieval_times', [])
            
            print(f"Loaded {len(self.documents)} documents")
    
    def _save_data(self):
        """Save index and documents"""
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_file))
            with open(self.docs_file, 'wb') as f:
                pickle.dump(self.documents, f)
            
            metadata = {
                'retrieval_times': self.retrieval_times,
                'model_name': self.model._modules['0'].auto_model.name_or_path,
                'num_documents': len(self.documents),
                'embedding_dim': self.embeddings.shape[1] if self.embeddings is not None else 0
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
        new_embeddings = self.model.encode(texts)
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
        print(f"Total documents: {len(self.documents)}")
    
    def load_text_file(self, file_path: str) -> List[str]:
        """Load and chunk text file"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"Loading file: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Simple chunking by paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # If no paragraphs, split by sentences
        if len(paragraphs) <= 1:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            paragraphs = [s + '.' for s in sentences]
        
        return paragraphs
    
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
        """Simple response generation using retrieved context"""
        if not context:
            return "No relevant information found."
        
        context_text = "\n".join([f"Doc {i+1} ({doc['source']}): {doc['text'][:200]}..." 
                                 for i, doc in enumerate(context)])
        
        prompt = f"""Based on the following context, answer the question:

Context:
{context_text}

Question: {query}

Answer:"""
        
        # Simple rule-based response (in real system, use LLM here)
        if "time" in query.lower() or "benchmark" in query.lower():
            avg_time = np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0
            return f"Average retrieval time: {avg_time:.2f}ms. Total retrievals: {len(self.retrieval_times)}. Documents in index: {len(self.documents)}"
        elif len(context) > 0:
            best_doc = context[0]
            return f"Based on {len(context)} retrieved documents, here's what I found from {best_doc['source']}: {best_doc['text'][:300]}..."
        else:
            return "No relevant information found."
    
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
            "total_documents": len(self.documents)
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
            "storage_dir": str(self.storage_dir)
        }

# CLI Interface
@click.group()
def cli():
    """Advanced RAG CLI with document upload and retrieval"""
    pass

@cli.command()
@click.option('--file', '-f', help='Text file to upload')
@click.option('--text', '-t', help='Direct text input')
@click.option('--source', '-s', default='manual', help='Source identifier')
@click.option('--storage', default='./rag_storage', help='Storage directory')
def upload(file, text, source, storage):
    """Upload documents to the RAG system"""
    rag = AdvancedRAG(storage_dir=storage)
    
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
@click.option('--storage', default='./rag_storage', help='Storage directory')
def search(query, top_k, storage):
    """Search for information in the RAG system"""
    rag = AdvancedRAG(storage_dir=storage)
    
    if len(rag.documents) == 0:
        print("❌ No documents in the system. Please upload some documents first.")
        return
    
    result = rag.query(query, top_k)
    
    print(f"\n🔍 Query: {result['query']}")
    print(f"⏱️  Retrieval time: {result['retrieval_time_ms']:.2f}ms")
    print(f"📄 Retrieved {len(result['retrieved_docs'])} documents")
    print(f"\n💬 Response: {result['response']}")
    
    print(f"\n📊 Retrieved Documents:")
    for i, (doc, score) in enumerate(zip(result['retrieved_docs'], result['scores'])):
        print(f"  {i+1}. [{doc['source']}] (Score: {score:.3f})")
        print(f"     {doc['text'][:150]}...")

@cli.command()
@click.option('--queries', '-q', help='Comma-separated queries for benchmarking')
@click.option('--iterations', '-i', default=5, help='Number of iterations per query')
@click.option('--storage', default='./rag_storage', help='Storage directory')
def benchmark(queries, iterations, storage):
    """Benchmark retrieval performance"""
    rag = AdvancedRAG(storage_dir=storage)
    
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
    
    print(f"\n📊 Benchmark Results:")
    print(f"📈 Overall: {results['overall']['avg_time_ms']:.2f}ms ± {results['overall']['std_time_ms']:.2f}ms")
    print(f"🔢 Total queries: {results['overall']['total_queries']}")
    
    print(f"\nQuery-wise results:")
    for query, stats in results.items():
        if query != "overall":
            print(f"  {query}: {stats['avg_time_ms']:.2f}ms ± {stats['std_time_ms']:.2f}ms")
    
    rag.save_benchmark_results(results)

@cli.command()
@click.option('--storage', default='./rag_storage', help='Storage directory')
def stats(storage):
    """Show system statistics"""
    rag = AdvancedRAG(storage_dir=storage)
    
    stats = rag.get_stats()
    
    print(f"\n📊 RAG System Statistics:")
    print(f"📄 Total documents: {stats['total_documents']}")
    print(f"🧠 Embedding dimension: {stats['embedding_dimension']}")
    print(f"🔍 Total retrievals: {stats['total_retrievals']}")
    print(f"⏱️  Avg retrieval time: {stats['avg_retrieval_time_ms']:.2f}ms")
    print(f"🤖 Model: {stats['model_name']}")
    print(f"💾 Storage: {stats['storage_dir']}")

@cli.command()
@click.option('--storage', default='./rag_storage', help='Storage directory')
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