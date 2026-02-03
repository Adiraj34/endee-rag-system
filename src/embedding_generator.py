"""
Embedding Generation Module
Handles conversion of text chunks into vector embeddings
"""

import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Embedding Generator for RAG System
    
    Converts text into dense vector embeddings using pre-trained models.
    These embeddings capture semantic meaning and enable similarity search.
    
    Supports:
    - Sentence Transformers (default, free)
    - OpenAI embeddings (requires API key)
    """
    
    def __init__(
        self, 
        model_name: str = "all-MiniLM-L6-v2",
        use_openai: bool = False,
        openai_api_key: str = None
    ):
        """
        Initialize Embedding Generator
        
        Args:
            model_name: Name of the embedding model
                       - "all-MiniLM-L6-v2" (384 dim, fast, free)
                       - "all-mpnet-base-v2" (768 dim, better quality, free)
            use_openai: Whether to use OpenAI embeddings
            openai_api_key: OpenAI API key (required if use_openai=True)
        """
        self.use_openai = use_openai
        self.model_name = model_name
        
        if use_openai:
            self._init_openai(openai_api_key)
        else:
            self._init_sentence_transformer()
    
    def _init_sentence_transformer(self):
        """
        Initialize Sentence Transformer model (free, offline-capable)
        """
        try:
            print(f"Loading embedding model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dimension = self.model.get_sentence_embedding_dimension()
            print(f"✓ Model loaded: {self.model_name} (dimension: {self.embedding_dimension})")
        
        except Exception as e:
            raise Exception(f"Error loading Sentence Transformer model: {str(e)}")
    
    def _init_openai(self, api_key: str):
        """
        Initialize OpenAI embeddings (requires API key)
        """
        if not api_key:
            raise ValueError("OpenAI API key is required when use_openai=True")
        
        try:
            import openai
            openai.api_key = api_key
            self.openai_client = openai
            self.embedding_dimension = 1536  # OpenAI ada-002 dimension
            print(f"✓ OpenAI embeddings initialized (dimension: {self.embedding_dimension})")
        
        except ImportError:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
        except Exception as e:
            raise Exception(f"Error initializing OpenAI: {str(e)}")
    
    def generate_embeddings(
        self, 
        texts: Union[str, List[str]]
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Generate embeddings for text(s)
        
        CRITICAL FOR RAG: Converts text into dense vectors that capture
        semantic meaning. These vectors are stored in ENDEE and used for
        similarity search.
        
        Args:
            texts: Single text string or list of text strings
        
        Returns:
            Numpy array(s) containing embeddings
        """
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
            return_single = True
        else:
            return_single = False
        
        # Generate embeddings
        if self.use_openai:
            embeddings = self._generate_openai_embeddings(texts)
        else:
            embeddings = self._generate_sentence_transformer_embeddings(texts)
        
        print(f"✓ Generated {len(embeddings)} embeddings (dimension: {self.embedding_dimension})")
        
        # Return single embedding if single text was provided
        if return_single:
            return embeddings[0]
        
        return embeddings
    
    def _generate_sentence_transformer_embeddings(
        self, 
        texts: List[str]
    ) -> List[np.ndarray]:
        """
        Generate embeddings using Sentence Transformers
        
        Args:
            texts: List of text strings
        
        Returns:
            List of numpy arrays (embeddings)
        """
        try:
            # Encode texts to embeddings
            # show_progress_bar for visibility during batch processing
            embeddings = self.model.encode(
                texts,
                show_progress_bar=len(texts) > 10,
                convert_to_numpy=True
            )
            
            # Convert to list of arrays
            return [np.array(emb) for emb in embeddings]
        
        except Exception as e:
            raise Exception(f"Error generating Sentence Transformer embeddings: {str(e)}")
    
    def _generate_openai_embeddings(
        self, 
        texts: List[str]
    ) -> List[np.ndarray]:
        """
        Generate embeddings using OpenAI API
        
        Args:
            texts: List of text strings
        
        Returns:
            List of numpy arrays (embeddings)
        """
        try:
            embeddings = []
            
            # Process in batches (OpenAI has rate limits)
            batch_size = 100
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                
                response = self.openai_client.Embedding.create(
                    input=batch,
                    model="text-embedding-ada-002"
                )
                
                batch_embeddings = [
                    np.array(item['embedding']) 
                    for item in response['data']
                ]
                embeddings.extend(batch_embeddings)
            
            return embeddings
        
        except Exception as e:
            raise Exception(f"Error generating OpenAI embeddings: {str(e)}")
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this generator
        
        Returns:
            Embedding dimension (e.g., 384, 768, 1536)
        """
        return self.embedding_dimension
    
    def get_model_info(self) -> dict:
        """
        Get information about the embedding model
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dimension,
            'provider': 'OpenAI' if self.use_openai else 'Sentence Transformers'
        }
