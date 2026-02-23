import time
import os
import json
import click
from typing import List, Dict, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import pickle

class SimpleRAGCLI:
    def __init__(self, storage_dir="./rag_storage"):
        """Initialize RAG system with TF-IDF vectorizer"""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        
        print("Loading TF-IDF vectorizer...")
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.document_vectors = None
        self.documents = []
        self.retrieval_times = []
        self.metadata_file = self.storage_dir / "metadata.json"
        self.vectors_file = self.storage_dir / "vectors.pkl"
        self.docs_file = self.storage_dir / "documents.pkl"
        
        # Load existing data if available
        self._load_existing()
        
    def _load_existing(self):
        """Load existing vectors and documents"""
        if self.vectors_file.exists() and self.docs_file.exists():
            print("Loading existing vectors and documents...")
            with open(self.vectors_file, 'rb') as f:
                self.document_vectors = pickle.load(f)
            with open(self.docs_file, 'rb') as f:
                self.documents = pickle.load(f)
            
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    metadata = json.load(f)
                    self.retrieval_times = metadata.get('retrieval_times', [])
                    # Re-fit the vectorizer with all document texts
                    all_texts = [doc['text'] for doc in self.documents]
                    self.vectorizer.fit(all_texts)
            
            print(f"Loaded {len(self.documents)} documents")
    
    def _save_data(self):
        """Save vectors and documents"""
        if self.document_vectors is not None:
            with open(self.vectors_file, 'wb') as f:
                pickle.dump(self.document_vectors, f)
            with open(self.docs_file, 'wb') as f:
                pickle.dump(self.documents, f)
            
            metadata = {
                'retrieval_times': self.retrieval_times,
                'num_documents': len(self.documents),
                'vector_dim': self.document_vectors.shape[1] if self.document_vectors is not None else 0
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
        
        # Generate TF-IDF vectors
        start_time = time.time()
        if self.document_vectors is None:
            self.document_vectors = self.vectorizer.fit_transform(texts)
        else:
            new_vectors = self.vectorizer.transform(texts)
            from scipy.sparse import vstack
            self.document_vectors = vstack([self.document_vectors, new_vectors])
        
        vectorization_time = time.time() - start_time
        
        # Save data
        self._save_data()
        
        print(f"Vectorization time: {vectorization_time:.4f}s for {len(texts)} documents")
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
        if self.document_vectors is None or len(self.documents) == 0:
            return [], [], 0.0
        
        start_time = time.time()
        
        # Generate query vector
        query_vector = self.vectorizer.transform([query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self.document_vectors).flatten()
        
        # Get top-k indices and scores
        top_indices = np.argsort(similarities)[::-1][:top_k]
        retrieved_docs = [self.documents[i] for i in top_indices]
        retrieval_scores = similarities[top_indices].tolist()
        
        retrieval_time = time.time() - start_time
        self.retrieval_times.append(retrieval_time)
        
        return retrieved_docs, retrieval_scores, retrieval_time
    
    def generate_response(self, query: str, context: List[Dict]) -> str:
        """Simple response generation using retrieved context"""
        if not context:
            return "No relevant information found."
        
        context_text = "\n".join([f"Doc {i+1} ({doc['source']}): {doc['text'][:200]}..." 
                                 for i, doc in enumerate(context)])
        
        # Simple rule-based response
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
            "vector_dimension": self.document_vectors.shape[1] if self.document_vectors is not None else 0,
            "total_retrievals": len(self.retrieval_times),
            "avg_retrieval_time_ms": np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0,
            "storage_dir": str(self.storage_dir)
        }

# CLI Interface
@click.group()
def cli():
    """Simple RAG CLI with document upload and retrieval"""
    pass

@cli.command()
@click.option('--file', '-f', help='Text file to upload')
@click.option('--text', '-t', help='Direct text input')
@click.option('--source', '-s', default='manual', help='Source identifier')
@click.option('--storage', default='./rag_storage', help='Storage directory')
def upload(file, text, source, storage):
    """Upload documents to the RAG system"""
    rag = SimpleRAGCLI(storage_dir=storage)
    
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
    rag = SimpleRAGCLI(storage_dir=storage)
    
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
    rag = SimpleRAGCLI(storage_dir=storage)
    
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
    rag = SimpleRAGCLI(storage_dir=storage)
    
    stats = rag.get_stats()
    
    print(f"\n📊 RAG System Statistics:")
    print(f"📄 Total documents: {stats['total_documents']}")
    print(f"🧠 Vector dimension: {stats['vector_dimension']}")
    print(f"🔍 Total retrievals: {stats['total_retrievals']}")
    print(f"⏱️  Avg retrieval time: {stats['avg_retrieval_time_ms']:.2f}ms")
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
