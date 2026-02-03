"""
RAG Engine - Core Retrieval Augmented Generation System
Orchestrates document processing, embedding, storage, and query answering
"""

import os
from typing import List, Dict, Optional
import uuid

from .document_processor import DocumentProcessor
from .embedding_generator import EmbeddingGenerator
from .endee_vector_store import EndeeVectorStore


class RAGEngine:
    """
    RAG (Retrieval Augmented Generation) Engine
    
    Complete RAG pipeline:
    1. Document ingestion and chunking
    2. Embedding generation
    3. Storage in ENDEE vector database
    4. Query processing and similarity search using ENDEE
    5. Context retrieval for answer generation
    
    This is the main orchestrator that connects all components.
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        vector_store_dir: str = "data/vector_store"
    ):
        """
        Initialize RAG Engine
        
        Args:
            embedding_model: Name of embedding model to use
            chunk_size: Maximum characters per document chunk
            chunk_overlap: Overlapping characters between chunks
            vector_store_dir: Directory for ENDEE vector store persistence
        """
        print("\n" + "="*70)
        print("INITIALIZING RAG ENGINE WITH ENDEE VECTOR DATABASE")
        print("="*70)
        
        # Initialize document processor
        print("\n[1/3] Initializing Document Processor...")
        self.doc_processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        print(f"    ✓ Chunk size: {chunk_size}, Overlap: {chunk_overlap}")
        
        # Initialize embedding generator
        print("\n[2/3] Initializing Embedding Generator...")
        self.embedding_generator = EmbeddingGenerator(model_name=embedding_model)
        embedding_dim = self.embedding_generator.get_embedding_dimension()
        print(f"    ✓ Model: {embedding_model}, Dimension: {embedding_dim}")
        
        # Initialize ENDEE vector store
        print("\n[3/3] Initializing ENDEE Vector Store...")
        self.vector_store = EndeeVectorStore(
            dimension=embedding_dim,
            persist_directory=vector_store_dir
        )
        print(f"    ✓ ENDEE initialized with dimension: {embedding_dim}")
        
        print("\n" + "="*70)
        print("RAG ENGINE READY")
        print("="*70 + "\n")
    
    def ingest_document(self, file_path: str) -> int:
        """
        Ingest a document into the RAG system
        
        Complete pipeline:
        1. Process document into chunks
        2. Generate embeddings for each chunk
        3. Store embeddings in ENDEE with metadata
        
        Args:
            file_path: Path to the document file (PDF or TXT)
        
        Returns:
            Number of chunks processed and stored
        """
        print("\n" + "="*70)
        print("DOCUMENT INGESTION PIPELINE")
        print("="*70)
        
        # Step 1: Process document into chunks
        print("\n[STEP 1/3] Processing document...")
        chunks = self.doc_processor.process_document(file_path)
        
        if not chunks:
            print("⚠ Warning: No chunks extracted from document")
            return 0
        
        # Step 2: Generate embeddings
        print(f"\n[STEP 2/3] Generating embeddings for {len(chunks)} chunks...")
        chunk_texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embedding_generator.generate_embeddings(chunk_texts)
        
        # Step 3: Store in ENDEE vector database
        print("\n[STEP 3/3] Storing embeddings in ENDEE...")
        
        # Prepare metadata and IDs
        metadata_list = []
        ids = []
        
        for chunk in chunks:
            # Create unique ID for each chunk
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            
            # Store all relevant metadata with the embedding
            metadata = {
                'text': chunk['text'],
                'source': chunk['source'],
                'chunk_id': chunk['chunk_id'],
                'start_char': chunk['start_char'],
                'end_char': chunk['end_char']
            }
            metadata_list.append(metadata)
        
        # Add to ENDEE vector store
        self.vector_store.add_embeddings(
            embeddings=embeddings,
            metadata=metadata_list,
            ids=ids
        )
        
        # Display stats
        stats = self.vector_store.get_stats()
        print(f"\n{'='*70}")
        print("INGESTION COMPLETE")
        print(f"{'='*70}")
        print(f"Total vectors in ENDEE: {stats['total_vectors']}")
        print(f"Storage size: {stats['storage_size_mb']:.2f} MB")
        print(f"{'='*70}\n")
        
        return len(chunks)
    
    def query(
        self, 
        question: str, 
        top_k: int = 10,
        similarity_threshold: float = 0.0
    ) -> Dict:
        """
        Process a query using RAG
        
        RAG Query Pipeline:
        1. Generate embedding for the question
        2. Use ENDEE to find most similar document chunks
        3. Return retrieved context for answer generation
        
        Args:
            question: User's question
            top_k: Number of most relevant chunks to retrieve
            similarity_threshold: Minimum similarity score (0-1)
        
        Returns:
            Dictionary containing:
            - question: Original question
            - retrieved_contexts: List of relevant text chunks
            - sources: Source documents
            - metadata: Full metadata of retrieved chunks
        """
        print("\n" + "="*70)
        print("RAG QUERY PIPELINE")
        print("="*70)
        print(f"\nQuestion: {question}")
        
        # Step 1: Generate query embedding
        print(f"\n[STEP 1/2] Generating query embedding...")
        query_embedding = self.embedding_generator.generate_embeddings(question)
        
        # Step 2: ENDEE similarity search
        print(f"\n[STEP 2/2] Searching ENDEE vector store (top_k={top_k})...")
        results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
            query_text=question,
            hybrid_alpha=0.7  # 70% vector, 30% lexical for balanced search
        )
        
        # Filter by similarity threshold
        filtered_results = [
            (metadata, score) 
            for metadata, score in results 
            if score >= similarity_threshold
        ]
        
        print(f"\n{'='*70}")
        print(f"FOUND {len(filtered_results)} RELEVANT CHUNKS")
        print(f"{'='*70}")
        
        # Display top results
        for idx, (metadata, score) in enumerate(filtered_results[:3], 1):
            print(f"\n[Chunk {idx}] Similarity: {score:.4f}")
            print(f"Source: {metadata.get('source', 'Unknown')}")
            preview = metadata.get('text', '')[:150]
            print(f"Preview: {preview}...")
        
        print(f"\n{'='*70}\n")
        
        # Prepare response
        response = {
            'question': question,
            'retrieved_contexts': [
                metadata.get('text', '') 
                for metadata, _ in filtered_results
            ],
            'sources': list(set([
                metadata.get('source', 'Unknown') 
                for metadata, _ in filtered_results
            ])),
            'metadata': filtered_results,
            'num_results': len(filtered_results)
        }
        
        return response
    
    def generate_answer(
        self, 
        question: str,
        top_k: int = 10,
        use_llm: bool = False,
        llm_api_key: Optional[str] = None
    ) -> Dict:
        """
        Generate answer to question using RAG
        
        Complete RAG workflow:
        1. Retrieve relevant contexts using ENDEE
        2. Generate answer based on retrieved contexts
        
        Args:
            question: User's question
            top_k: Number of chunks to retrieve
            use_llm: Whether to use LLM for answer generation
            llm_api_key: API key for LLM (OpenAI)
        
        Returns:
            Dictionary with question, answer, and sources
        """
        # Retrieve relevant contexts
        rag_results = self.query(question, top_k=top_k)
        
        if not rag_results['retrieved_contexts']:
            return {
                'question': question,
                'answer': "I couldn't find relevant information in the uploaded documents to answer this question.",
                'sources': [],
                'contexts': []
            }
        
        # Generate answer
        if use_llm and llm_api_key:
            answer = self._generate_llm_answer(
                question, 
                rag_results['retrieved_contexts'],
                llm_api_key
            )
        else:
            # Simple extractive approach (return most relevant context)
            answer = self._generate_extractive_answer(
                question,
                rag_results['retrieved_contexts']
            )
        
        return {
            'question': question,
            'answer': answer,
            'sources': rag_results['sources'],
            'contexts': rag_results['retrieved_contexts'][:3]  # Top 3 contexts
        }
    
    def _generate_extractive_answer(
        self, 
        question: str,
        contexts: List[str]
    ) -> str:
        """
        Generate answer by intelligently extracting and synthesizing context
        
        Enhanced extractive approach with better formatting and relevance
        """
        if not contexts:
            return "No relevant information found."
        
        # Extract key sentences that might contain the answer
        relevant_sentences = []
        question_lower = question.lower()
        question_keywords = set(word for word in question_lower.split() 
                               if len(word) > 3 and word not in 
                               {'what', 'when', 'where', 'which', 'who', 'how', 'does', 'are', 'the', 'this', 'that', 'these', 'those'})
        
        # Process top contexts to extract most relevant sentences
        for context in contexts[:5]:
            sentences = context.replace('!', '.').replace('?', '.').split('.')
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 20:  # Skip very short sentences
                    continue
                
                sentence_lower = sentence.lower()
                # Check if sentence contains question keywords
                keyword_matches = sum(1 for keyword in question_keywords if keyword in sentence_lower)
                
                if keyword_matches >= 1 or len(relevant_sentences) < 2:
                    relevant_sentences.append((sentence, keyword_matches))
        
        # Sort by keyword matches and take top sentences
        relevant_sentences.sort(key=lambda x: x[1], reverse=True)
        
        # Build comprehensive answer
        if not relevant_sentences:
            return f"Based on the available information:\n\n{contexts[0][:500]}..."
        
        answer_parts = []
        seen_content = set()
        
        # Add most relevant sentences without duplication
        for sentence, _ in relevant_sentences[:4]:
            # Simple deduplication
            sentence_key = sentence[:50].lower()
            if sentence_key not in seen_content:
                answer_parts.append(sentence)
                seen_content.add(sentence_key)
        
        if answer_parts:
            answer = "\n\n".join(answer_parts)
        else:
            answer = contexts[0][:600]
        
        # Add source indicator
        answer = f"**Answer based on the documents:**\n\n{answer}"
        
        return answer
    
    def _generate_llm_answer(
        self,
        question: str,
        contexts: List[str],
        api_key: str
    ) -> str:
        """
        Generate answer using LLM (OpenAI GPT)
        
        Constructs prompt with retrieved contexts and generates answer
        """
        try:
            import openai
            openai.api_key = api_key
            
            # Construct prompt with contexts
            context_text = "\n\n".join([
                f"Context {i+1}:\n{ctx}" 
                for i, ctx in enumerate(contexts[:5])
            ])
            
            prompt = f"""Answer the following question based ONLY on the provided contexts. 
If the answer is not in the contexts, say "I don't have enough information to answer this question."

Contexts:
{context_text}

Question: {question}

Answer:"""
            
            # Generate answer using GPT
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based only on provided context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            return response['choices'][0]['message']['content']
        
        except Exception as e:
            print(f"⚠ Warning: LLM generation failed: {str(e)}")
            return self._generate_extractive_answer(question, contexts)
    
    def get_store_stats(self) -> Dict:
        """
        Get statistics about the ENDEE vector store
        
        Returns:
            Dictionary with store statistics
        """
        return self.vector_store.get_stats()
    
    def clear_store(self):
        """
        Clear all data from ENDEE vector store
        """
        self.vector_store.clear()
        print("✓ Vector store cleared")
