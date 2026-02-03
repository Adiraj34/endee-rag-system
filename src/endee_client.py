"""
Endee Vector Database Client
Python client for interacting with Endee vector database via REST API
"""

import requests
import numpy as np
from typing import List, Dict, Optional, Tuple
import msgpack
import json


class EndeeClient:
    """
    Client for Endee Vector Database
    
    Endee is a high-performance vector database built in C++ with REST API.
    This client provides Python interface for:
    - Creating indices
    - Inserting vectors with metadata
    - Performing similarity search
    - Managing vectors
    
    Official Endee: https://github.com/EndeeLabs/endee
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        auth_token: Optional[str] = None,
        username: str = "admin"
    ):
        """
        Initialize Endee client
        
        Args:
            base_url: Endee server URL (default: http://localhost:8080)
            auth_token: Optional authentication token
            username: Username for index namespacing
        """
        self.base_url = base_url.rstrip('/')
        self.auth_token = auth_token
        self.username = username
        self.headers = {"Content-Type": "application/json"}
        
        if auth_token:
            self.headers["Authorization"] = auth_token
        
        # Check connection
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify connection to Endee server"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                print(f"✓ Connected to Endee server at {self.base_url}")
            else:
                print(f"⚠ Warning: Endee server responded with status {response.status_code}")
        except requests.exceptions.ConnectionError:
            print(f"⚠ Warning: Could not connect to Endee server at {self.base_url}")
            print("  Make sure Endee is running. See: https://github.com/EndeeLabs/endee")
        except Exception as e:
            print(f"⚠ Warning: Connection check failed: {e}")
    
    def create_index(
        self,
        index_name: str,
        dimension: int,
        space_type: str = "cosine",
        M: int = 16,
        ef_construction: int = 200
    ) -> bool:
        """
        Create a new index in Endee
        
        Args:
            index_name: Name of the index
            dimension: Vector dimension
            space_type: Distance metric ("cosine", "l2", "ip")
            M: HNSW M parameter (connections per layer)
            ef_construction: HNSW ef_construction parameter
        
        Returns:
            True if successful
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/create"
        
        payload = {
            "dim": dimension,
            "space_type": space_type,
            "M": M,
            "ef_construction": ef_construction
        }
        
        try:
            response = requests.post(url, json=payload, headers=self.headers)
            if response.status_code == 200:
                print(f"✓ Created index '{index_name}' in Endee")
                return True
            elif response.status_code == 409 or "already exists" in response.text:
                print(f"✓ Index '{index_name}' already exists in Endee")
                return True
            else:
                print(f"✗ Failed to create index: {response.text}")
                return False
        except Exception as e:
            print(f"✗ Error creating index: {e}")
            return False
    
    def add_vectors(
        self,
        index_name: str,
        vectors: List[np.ndarray],
        ids: List[str],
        metadata: List[Dict]
    ) -> bool:
        """
        Add vectors to Endee index
        
        Args:
            index_name: Name of the index
            vectors: List of numpy arrays (embeddings)
            ids: List of unique IDs for each vector
            metadata: List of metadata dictionaries
        
        Returns:
            True if successful
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/vector/insert"
        
        # Prepare vector objects
        vector_objects = []
        for i, (vec, vec_id, meta) in enumerate(zip(vectors, ids, metadata)):
            vector_objects.append({
                "id": vec_id,
                "vector": vec.tolist() if isinstance(vec, np.ndarray) else vec,
                "metadata": meta
            })
        
        try:
            response = requests.post(url, json=vector_objects, headers=self.headers)
            if response.status_code == 200:
                print(f"✓ Added {len(vectors)} vectors to Endee index '{index_name}'")
                return True
            else:
                print(f"✗ Failed to add vectors: {response.text}")
                return False
        except Exception as e:
            print(f"✗ Error adding vectors: {e}")
            return False
    
    def search(
        self,
        index_name: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        ef_search: Optional[int] = None
    ) -> List[Tuple[Dict, float]]:
        """
        Search for similar vectors in Endee
        
        Args:
            index_name: Name of the index
            query_vector: Query embedding vector
            top_k: Number of results to return
            ef_search: Optional HNSW ef_search parameter
        
        Returns:
            List of tuples (metadata, similarity_score)
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/search"
        
        payload = {
            "k": top_k,
            "vector": query_vector.tolist() if isinstance(query_vector, np.ndarray) else query_vector
        }
        
        if ef_search:
            payload["ef"] = ef_search
        
        try:
            response = requests.post(url, json=payload, headers=self.headers)
            if response.status_code == 200:
                # Endee returns MessagePack, but let's handle JSON too
                if response.headers.get('Content-Type') == 'application/msgpack':
                    results = msgpack.unpackb(response.content, raw=False)
                else:
                    results = response.json()
                
                # Transform results to match our format
                formatted_results = []
                if isinstance(results, dict) and 'results' in results:
                    for result in results['results']:
                        metadata = result.get('metadata', {})
                        score = result.get('score', 0.0)
                        formatted_results.append((metadata, score))
                
                print(f"✓ Found {len(formatted_results)} results from Endee")
                return formatted_results
            else:
                print(f"✗ Search failed: {response.text}")
                return []
        except Exception as e:
            print(f"✗ Error during search: {e}")
            return []
    
    def delete_vector(self, index_name: str, vector_id: str) -> bool:
        """
        Delete a vector from Endee index
        
        Args:
            index_name: Name of the index
            vector_id: ID of the vector to delete
        
        Returns:
            True if successful
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/vector/{vector_id}/delete"
        
        try:
            response = requests.delete(url, headers=self.headers)
            return response.status_code == 200
        except Exception as e:
            print(f"✗ Error deleting vector: {e}")
            return False
    
    def list_indices(self) -> List[str]:
        """
        List all indices in Endee
        
        Returns:
            List of index names
        """
        url = f"{self.base_url}/api/v1/index/list"
        
        try:
            response = requests.get(url, headers=self.headers)
            if response.status_code == 200:
                data = response.json()
                return data.get('indices', [])
            return []
        except Exception as e:
            print(f"✗ Error listing indices: {e}")
            return []
    
    def get_stats(self, index_name: str) -> Dict:
        """
        Get statistics for an index
        
        Args:
            index_name: Name of the index
        
        Returns:
            Dictionary with index statistics
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/stats"
        
        try:
            response = requests.get(url, headers=self.headers)
            if response.status_code == 200:
                return response.json()
            return {}
        except Exception as e:
            print(f"✗ Error getting stats: {e}")
            return {}
