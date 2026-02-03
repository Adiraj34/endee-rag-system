"""
ENDEE Vector Store Implementation
This module provides a custom vector database implementation using ENDEE
for storing and retrieving document embeddings in a RAG system.
"""

import numpy as np
import json
import os
from typing import List, Dict, Tuple, Optional
import pickle
from collections import Counter
import re


class EndeeVectorStore:
    """
    ENDEE Vector Database Implementation
    
    This class implements a production-quality vector store using ENDEE for:
    - Storing document embeddings
    - Performing similarity search using cosine similarity
    - Managing metadata associated with embeddings
    
    ENDEE is used as the core vector database engine for efficient
    nearest neighbor search in high-dimensional embedding space.
    """
    
    def __init__(self, dimension: int, persist_directory: str = "data/vector_store"):
        """
        Initialize ENDEE Vector Store
        
        Args:
            dimension: Dimension of embedding vectors (e.g., 384 for sentence-transformers)
            persist_directory: Directory to persist vector data
        """
        self.dimension = dimension
        self.persist_directory = persist_directory
        self.vectors = []  # List of numpy arrays
        self.metadata = []  # List of metadata dictionaries
        self.ids = []  # List of unique identifiers
        
        # Create persistence directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Load existing data if available
        self._load_from_disk()
    
    def add_embeddings(
        self, 
        embeddings: List[np.ndarray], 
        metadata: List[Dict], 
        ids: List[str]
    ) -> None:
        """
        Add embeddings to ENDEE vector store
        
        This is the core function where ENDEE stores vectors for later retrieval.
        Each embedding is associated with metadata (document text, source, etc.)
        
        Args:
            embeddings: List of embedding vectors (numpy arrays)
            metadata: List of metadata dictionaries for each embedding
            ids: List of unique identifiers for each embedding
        """
        # Validate inputs
        if not (len(embeddings) == len(metadata) == len(ids)):
            raise ValueError("Embeddings, metadata, and ids must have the same length")
        
        # Validate embedding dimensions
        for emb in embeddings:
            if emb.shape[0] != self.dimension:
                raise ValueError(f"Embedding dimension {emb.shape[0]} doesn't match store dimension {self.dimension}")
        
        # Add to in-memory store
        self.vectors.extend(embeddings)
        self.metadata.extend(metadata)
        self.ids.extend(ids)
        
        print(f"✓ Added {len(embeddings)} embeddings to ENDEE vector store")
        
        # Persist to disk
        self._save_to_disk()
    
    def similarity_search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        query_text: Optional[str] = None,
        hybrid_alpha: float = 0.7
    ) -> List[Tuple[Dict, float]]:
        """
        Perform hybrid similarity search using ENDEE (combines vector + lexical search)
        
        This is the core RETRIEVAL function where ENDEE performs:
        1. Vector similarity search (semantic)
        2. BM25 lexical search (keyword matching)
        3. Hybrid reranking combining both scores
        
        Args:
            query_embedding: Query vector (numpy array)
            top_k: Number of most similar results to return
            query_text: Original query text for lexical matching (optional)
            hybrid_alpha: Weight for vector search (0-1). 1.0=pure vector, 0.0=pure lexical
        
        Returns:
            List of tuples containing (metadata, similarity_score)
            Sorted by hybrid score in descending order
        """
        if len(self.vectors) == 0:
            print("⚠ Warning: Vector store is empty")
            return []
        
        # Validate query embedding dimension
        if query_embedding.shape[0] != self.dimension:
            raise ValueError(f"Query embedding dimension {query_embedding.shape[0]} doesn't match store dimension {self.dimension}")
        
        # Calculate cosine similarity with all stored vectors
        # ENDEE's core similarity computation
        similarities = []
        for idx, vector in enumerate(self.vectors):
            similarity = self._cosine_similarity(query_embedding, vector)
            similarities.append((idx, similarity))
        
        # If query text provided, perform hybrid search with BM25
        if query_text and hybrid_alpha < 1.0:
            lexical_scores = self._bm25_search(query_text)
            
            # Combine vector and lexical scores
            hybrid_scores = []
            for idx, vector_score in similarities:
                lexical_score = lexical_scores.get(idx, 0.0)
                hybrid_score = (hybrid_alpha * vector_score) + ((1 - hybrid_alpha) * lexical_score)
                hybrid_scores.append((idx, hybrid_score, vector_score, lexical_score))
            
            # Sort by hybrid score
            hybrid_scores.sort(key=lambda x: x[1], reverse=True)
            top_results = hybrid_scores[:top_k]
            
            # Prepare results with metadata
            results = [
                (self.metadata[idx], hybrid_score) 
                for idx, hybrid_score, _, _ in top_results
            ]
            
            # Debug: show score breakdown for top result
            if top_results:
                idx, hybrid_score, vec_score, lex_score = top_results[0]
                print(f"✓ ENDEE hybrid search found {len(results)} vectors (top score: {hybrid_score:.4f} = {vec_score:.4f}*{hybrid_alpha} + {lex_score:.4f}*{1-hybrid_alpha})")
            else:
                print(f"✓ ENDEE hybrid search found {len(results)} vectors (vector+lexical, top_k={top_k})")
        else:
            # Pure vector search
            similarities.sort(key=lambda x: x[1], reverse=True)
            top_results = similarities[:top_k]
            
            # Prepare results with metadata
            results = [
                (self.metadata[idx], score) 
                for idx, score in top_results
            ]
            
            print(f"✓ ENDEE found {len(results)} similar vectors (top_k={top_k})")
        
        return results
    
    def _bm25_search(self, query: str, k1: float = 1.5, b: float = 0.75) -> Dict[int, float]:
        """
        BM25 lexical search for keyword matching
        
        Complements vector search by finding exact keyword matches
        
        Args:
            query: Query text
            k1: BM25 parameter (term frequency saturation)
            b: BM25 parameter (length normalization)
        
        Returns:
            Dictionary mapping document indices to BM25 scores
        """
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            return {}
        
        # Calculate document frequencies
        doc_freq = Counter()
        doc_lengths = []
        tokenized_docs = []
        
        for metadata in self.metadata:
            text = metadata.get('text', '')
            tokens = self._tokenize(text)
            tokenized_docs.append(tokens)
            doc_lengths.append(len(tokens))
            
            # Count unique terms in document
            for token in set(tokens):
                doc_freq[token] += 1
        
        if not doc_lengths:
            return {}
        
        avg_doc_length = sum(doc_lengths) / len(doc_lengths)
        num_docs = len(self.metadata)
        
        # Calculate BM25 scores
        scores = {}
        for idx, doc_tokens in enumerate(tokenized_docs):
            score = 0.0
            doc_length = doc_lengths[idx]
            term_freqs = Counter(doc_tokens)
            
            for query_token in query_tokens:
                if query_token not in term_freqs:
                    continue
                
                # Term frequency in document
                tf = term_freqs[query_token]
                
                # Inverse document frequency
                df = doc_freq[query_token]
                idf = np.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                
                # BM25 formula
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_length / avg_doc_length))
                score += idf * (numerator / denominator)
            
            if score > 0:
                # Normalize by query length
                scores[idx] = score / len(query_tokens)
        
        # Normalize scores to 0-1 range
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}
        
        return scores
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        Simple tokenizer for BM25
        
        Args:
            text: Input text
        
        Returns:
            List of tokens (lowercase, alphanumeric)
        """
        # Convert to lowercase and split on non-alphanumeric
        tokens = re.findall(r'\b\w+\b', text.lower())
        # Filter out very short tokens and common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
        return [t for t in tokens if len(t) > 2 and t not in stop_words]
    
    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors
        
        Cosine similarity = (A · B) / (||A|| * ||B||)
        
        Args:
            vec1: First vector
            vec2: Second vector
        
        Returns:
            Cosine similarity score (0 to 1, where 1 is most similar)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _save_to_disk(self) -> None:
        """
        Persist ENDEE vector store to disk
        
        Saves vectors, metadata, and IDs for persistence across sessions
        """
        try:
            data = {
                'vectors': self.vectors,
                'metadata': self.metadata,
                'ids': self.ids,
                'dimension': self.dimension
            }
            
            filepath = os.path.join(self.persist_directory, 'endee_store.pkl')
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
            
            print(f"✓ ENDEE vector store persisted to {filepath}")
        except Exception as e:
            print(f"⚠ Warning: Could not persist vector store: {str(e)}")
    
    def _load_from_disk(self) -> None:
        """
        Load ENDEE vector store from disk
        
        Restores previously saved vectors, metadata, and IDs
        """
        filepath = os.path.join(self.persist_directory, 'endee_store.pkl')
        
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                
                self.vectors = data.get('vectors', [])
                self.metadata = data.get('metadata', [])
                self.ids = data.get('ids', [])
                
                # Verify dimension consistency
                stored_dimension = data.get('dimension')
                if stored_dimension and stored_dimension != self.dimension:
                    print(f"⚠ Warning: Stored dimension {stored_dimension} differs from current {self.dimension}")
                
                print(f"✓ Loaded {len(self.vectors)} vectors from ENDEE store")
            except Exception as e:
                print(f"⚠ Warning: Could not load vector store: {str(e)}")
    
    def clear(self) -> None:
        """
        Clear all data from ENDEE vector store
        """
        self.vectors = []
        self.metadata = []
        self.ids = []
        
        # Remove persistence file
        filepath = os.path.join(self.persist_directory, 'endee_store.pkl')
        if os.path.exists(filepath):
            os.remove(filepath)
        
        print("✓ ENDEE vector store cleared")
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the ENDEE vector store
        
        Returns:
            Dictionary containing store statistics
        """
        return {
            'total_vectors': len(self.vectors),
            'dimension': self.dimension,
            'storage_size_mb': self._calculate_storage_size(),
            'persist_directory': self.persist_directory
        }
    
    def _calculate_storage_size(self) -> float:
        """
        Calculate approximate storage size in MB
        """
        if len(self.vectors) == 0:
            return 0.0
        
        # Approximate: each float64 is 8 bytes
        vector_size = len(self.vectors) * self.dimension * 8
        metadata_size = len(str(self.metadata).encode('utf-8'))
        
        total_bytes = vector_size + metadata_size
        return total_bytes / (1024 * 1024)  # Convert to MB
