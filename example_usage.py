"""
Example Usage of ENDEE RAG System
Demonstrates basic workflow: ingest documents and ask questions
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.rag_engine import RAGEngine


def main():
    """
    Example demonstration of ENDEE RAG System
    """
    
    print("\n" + "="*70)
    print("ENDEE RAG SYSTEM - EXAMPLE USAGE")
    print("="*70 + "\n")
    
    # Step 1: Initialize RAG Engine
    print("[1] Initializing RAG Engine with ENDEE...\n")
    rag = RAGEngine(
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=1000,  # Optimized for better context
        chunk_overlap=200  # Optimized overlap
    )
    
    # Step 2: Ingest a sample document
    print("\n[2] Ingesting sample document...\n")
    
    # Create a sample document
    sample_doc_path = "data/uploads/sample_document.txt"
    Path("data/uploads").mkdir(parents=True, exist_ok=True)
    
    sample_content = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is the simulation of human intelligence by machines.
    Machine Learning (ML) is a subset of AI that enables systems to learn from data
    without being explicitly programmed.
    
    Deep Learning is a subset of Machine Learning that uses neural networks with
    multiple layers. It has achieved remarkable success in image recognition,
    natural language processing, and game playing.
    
    Natural Language Processing (NLP) is a field of AI focused on the interaction
    between computers and human language. It enables machines to understand, interpret,
    and generate human language.
    
    Vector databases are crucial for AI applications as they enable efficient
    similarity search in high-dimensional spaces. They are particularly important
    for Retrieval Augmented Generation (RAG) systems, which combine information
    retrieval with language generation.
    
    RAG systems work by first retrieving relevant documents from a knowledge base,
    then using those documents as context to generate accurate answers. This approach
    reduces hallucinations and grounds responses in factual information.
    """
    
    with open(sample_doc_path, 'w') as f:
        f.write(sample_content)
    
    # Ingest the document
    num_chunks = rag.ingest_document(sample_doc_path)
    print(f"\n✅ Document ingested: {num_chunks} chunks stored in ENDEE\n")
    
    # Step 3: Ask questions
    print("\n[3] Asking questions using RAG...\n")
    
    questions = [
        "What is machine learning?",
        "What are vector databases used for?",
        "How do RAG systems work?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*70}")
        print(f"Question {i}: {question}")
        print('='*70)
        
        # Get answer
        result = rag.generate_answer(
            question=question,
            top_k=10  # Optimized for better coverage
        )
        
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources: {', '.join(result['sources'])}")
    
    # Step 4: Show vector store statistics
    print("\n\n[4] ENDEE Vector Store Statistics\n")
    stats = rag.get_store_stats()
    print(f"Total Vectors: {stats['total_vectors']}")
    print(f"Embedding Dimension: {stats['dimension']}")
    print(f"Storage Size: {stats['storage_size_mb']:.2f} MB")
    
    print("\n" + "="*70)
    print("EXAMPLE COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)
