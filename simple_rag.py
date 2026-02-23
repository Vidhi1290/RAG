import time
import os
import json
from typing import List, Dict, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class SimpleRAG:
    def __init__(self):
        """Initialize RAG system with TF-IDF vectorizer"""
        print("Loading TF-IDF vectorizer...")
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.document_vectors = None
        self.documents = []
        self.retrieval_times = []
        
    def add_documents(self, texts: List[str]) -> None:
        """Add documents to the RAG system"""
        print(f"Adding {len(texts)} documents...")
        self.documents.extend(texts)
        
        # Generate TF-IDF vectors
        start_time = time.time()
        if self.document_vectors is None:
            self.document_vectors = self.vectorizer.fit_transform(texts)
        else:
            new_vectors = self.vectorizer.transform(texts)
            from scipy.sparse import vstack
            self.document_vectors = vstack([self.document_vectors, new_vectors])
        
        vectorization_time = time.time() - start_time
        print(f"Vectorization time: {vectorization_time:.4f}s for {len(texts)} documents")
        
    def retrieve(self, query: str, top_k: int = 3) -> Tuple[List[str], List[float], float]:
        """Retrieve most relevant documents with timing"""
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
    
    def generate_response(self, query: str, context: List[str]) -> str:
        """Simple response generation using retrieved context"""
        context_text = "\n".join([f"Doc {i+1}: {doc}" for i, doc in enumerate(context)])
        
        prompt = f"""Based on the following context, answer the question:

Context:
{context_text}

Question: {query}

Answer:"""
        
        # Simple rule-based response (in real system, use LLM here)
        if "time" in query.lower() or "benchmark" in query.lower():
            avg_time = np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0
            return f"Average retrieval time: {avg_time:.2f}ms. Total retrievals: {len(self.retrieval_times)}"
        elif len(context) > 0:
            return f"Based on {len(context)} retrieved documents, here's what I found: {context[0][:200]}..."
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
            "avg_retrieval_time_ms": np.mean(self.retrieval_times) * 1000 if self.retrieval_times else 0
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
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Benchmark results saved to {filename}")

def main():
    """Demo the simple RAG system"""
    # Initialize RAG
    rag = SimpleRAG()
    
    # Sample documents
    documents = [
        "RAG stands for Retrieval-Augmented Generation, a technique that combines retrieval systems with language models.",
        "FAISS is a library for efficient similarity search and clustering of dense vectors developed by Facebook AI.",
        "Sentence transformers are models that can convert sentences into meaningful vector embeddings.",
        "Benchmarking is important to measure the performance of retrieval systems in terms of speed and accuracy.",
        "Vector databases store high-dimensional vectors and enable fast similarity search operations.",
        "Embeddings are numerical representations of text that capture semantic meaning and relationships.",
        "Retrieval time is a critical metric for RAG systems, especially for real-time applications.",
        "Top-k retrieval returns the k most relevant documents based on similarity scores."
    ]
    
    # Add documents
    rag.add_documents(documents)
    
    # Sample queries
    queries = [
        "What is RAG?",
        "How does FAISS work?",
        "What are embeddings?",
        "Why is benchmarking important?",
        "What is retrieval time?"
    ]
    
    print("\n=== RAG Query Demo ===")
    for query in queries:
        result = rag.query(query)
        print(f"\nQuery: {query}")
        print(f"Response: {result['response']}")
        print(f"Retrieval time: {result['retrieval_time_ms']:.2f}ms")
        print(f"Retrieved {len(result['retrieved_docs'])} documents")
    
    print("\n=== Benchmarking ===")
    benchmark_results = rag.benchmark_retrieval(queries, iterations=5)
    
    print("\nQuery-wise results:")
    for query, stats in benchmark_results.items():
        if query != "overall":
            print(f"{query}: {stats['avg_time_ms']:.2f}ms ± {stats['std_time_ms']:.2f}ms")
    
    print(f"\nOverall: {benchmark_results['overall']['avg_time_ms']:.2f}ms ± {benchmark_results['overall']['std_time_ms']:.2f}ms")
    print(f"Min: {benchmark_results['overall']['min_time_ms']:.2f}ms, Max: {benchmark_results['overall']['max_time_ms']:.2f}ms")
    
    # Save results
    rag.save_benchmark_results(benchmark_results)

if __name__ == "__main__":
    main()
