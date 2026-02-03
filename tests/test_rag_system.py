"""
Unit Tests for ENDEE RAG System
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from endee_vector_store import EndeeVectorStore


class TestEndeeVectorStore(unittest.TestCase):
    """Test ENDEE Vector Store functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.dimension = 384
        self.store = EndeeVectorStore(
            dimension=self.dimension,
            persist_directory="data/test_vector_store"
        )
        self.store.clear()  # Start with clean store
    
    def test_add_embeddings(self):
        """Test adding embeddings to store"""
        # Create sample embeddings
        embeddings = [
            np.random.rand(self.dimension),
            np.random.rand(self.dimension)
        ]
        metadata = [
            {'text': 'Sample text 1', 'source': 'test.txt'},
            {'text': 'Sample text 2', 'source': 'test.txt'}
        ]
        ids = ['id1', 'id2']
        
        # Add to store
        self.store.add_embeddings(embeddings, metadata, ids)
        
        # Verify
        stats = self.store.get_stats()
        self.assertEqual(stats['total_vectors'], 2)
    
    def test_similarity_search(self):
        """Test similarity search"""
        # Add sample embeddings
        embeddings = [
            np.random.rand(self.dimension),
            np.random.rand(self.dimension),
            np.random.rand(self.dimension)
        ]
        metadata = [
            {'text': 'Machine learning', 'source': 'test.txt'},
            {'text': 'Deep learning', 'source': 'test.txt'},
            {'text': 'Natural language processing', 'source': 'test.txt'}
        ]
        ids = ['id1', 'id2', 'id3']
        
        self.store.add_embeddings(embeddings, metadata, ids)
        
        # Search with first embedding (should be most similar to itself)
        query = embeddings[0]
        results = self.store.similarity_search(query, top_k=3)
        
        # Verify results
        self.assertEqual(len(results), 3)
        self.assertIsInstance(results[0], tuple)
        
        # First result should have highest similarity
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
    
    def test_cosine_similarity(self):
        """Test cosine similarity calculation"""
        vec1 = np.array([1, 0, 0])
        vec2 = np.array([1, 0, 0])
        vec3 = np.array([0, 1, 0])
        
        # Identical vectors
        sim1 = EndeeVectorStore._cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(sim1, 1.0)
        
        # Orthogonal vectors
        sim2 = EndeeVectorStore._cosine_similarity(vec1, vec3)
        self.assertAlmostEqual(sim2, 0.0)
    
    def tearDown(self):
        """Clean up after tests"""
        self.store.clear()


class TestDocumentProcessor(unittest.TestCase):
    """Test Document Processor functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        from document_processor import DocumentProcessor
        self.processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
    
    def test_chunk_text(self):
        """Test text chunking"""
        text = "This is a test. " * 50  # Create long text
        chunks = self.processor.chunk_text(text)
        
        # Verify chunks created
        self.assertGreater(len(chunks), 0)
        
        # Verify chunk structure
        self.assertIn('text', chunks[0])
        self.assertIn('chunk_id', chunks[0])
        self.assertIn('start_char', chunks[0])
    
    def test_clean_text(self):
        """Test text cleaning"""
        dirty_text = "This  has   multiple    spaces\n\n\nand newlines"
        clean = self.processor.clean_text(dirty_text)
        
        self.assertNotIn('  ', clean)  # No double spaces
        self.assertNotIn('\n\n', clean)  # No multiple newlines


if __name__ == '__main__':
    unittest.main()
