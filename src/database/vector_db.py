"""
Vector Database Module

Handles face embedding storage and similarity search using Qdrant or FAISS.
Optimized for fast nearest neighbor searches across large face databases.
"""

import numpy as np
import logging
import json
import pickle
from typing import List, Dict, Any, Tuple, Optional, Union
from pathlib import Path
import uuid

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

logger = logging.getLogger(__name__)

class VectorDatabase:
    """Abstract base class for vector databases"""
    
    def add_embedding(self, embedding_id: str, embedding: np.ndarray, 
                     metadata: Dict[str, Any] = None) -> bool:
        """Add an embedding to the database"""
        raise NotImplementedError
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 10,
                      threshold: float = 0.0) -> List[Tuple[str, float, Dict]]:
        """Search for similar embeddings"""
        raise NotImplementedError
    
    def delete_embedding(self, embedding_id: str) -> bool:
        """Delete an embedding from the database"""
        raise NotImplementedError
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        raise NotImplementedError

class QdrantVectorDB(VectorDatabase):
    """Qdrant vector database implementation"""
    
    def __init__(self, collection_name: str, host: str = "localhost", port: int = 6333):
        """
        Initialize Qdrant vector database
        
        Args:
            collection_name: Name of the collection
            host: Qdrant server host
            port: Qdrant server port
        """
        if not QDRANT_AVAILABLE:
            raise ImportError("Qdrant client not available. Install with: pip install qdrant-client")
        
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port)
        self.vector_size = 512  # Standard face embedding size
        
        self._init_collection()
    
    def _init_collection(self):
        """Initialize Qdrant collection"""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_exists = any(c.name == self.collection_name for c in collections.collections)
            
            if not collection_exists:
                # Create collection
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created Qdrant collection: {self.collection_name}")
            else:
                logger.info(f"Using existing Qdrant collection: {self.collection_name}")
                
        except Exception as e:
            logger.error(f"Error initializing Qdrant collection: {e}")
            raise
    
    def add_embedding(self, embedding_id: str, embedding: np.ndarray, 
                     metadata: Dict[str, Any] = None) -> bool:
        """Add embedding to Qdrant"""
        try:
            if metadata is None:
                metadata = {}
            
            # Ensure embedding is normalized and correct size
            if len(embedding) != self.vector_size:
                logger.warning(f"Embedding size mismatch: {len(embedding)} vs {self.vector_size}")
                return False
            
            embedding_norm = embedding / (np.linalg.norm(embedding) + 1e-7)
            
            point = PointStruct(
                id=embedding_id,
                vector=embedding_norm.tolist(),
                payload=metadata
            )
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Error adding embedding to Qdrant: {e}")
            return False
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 10,
                      threshold: float = 0.0) -> List[Tuple[str, float, Dict]]:
        """Search for similar embeddings in Qdrant"""
        try:
            # Normalize query embedding
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-7)
            
            # Search in Qdrant
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_norm.tolist(),
                limit=top_k,
                score_threshold=threshold
            )
            
            # Convert results to standard format
            results = []
            for hit in search_result:
                results.append((
                    str(hit.id),
                    float(hit.score),
                    hit.payload or {}
                ))
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching in Qdrant: {e}")
            return []
    
    def delete_embedding(self, embedding_id: str) -> bool:
        """Delete embedding from Qdrant"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=[embedding_id]
            )
            return True
            
        except Exception as e:
            logger.error(f"Error deleting embedding from Qdrant: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Qdrant collection statistics"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'total_vectors': info.points_count,
                'vector_size': info.config.params.vectors.size,
                'distance_metric': info.config.params.vectors.distance.value
            }
            
        except Exception as e:
            logger.error(f"Error getting Qdrant stats: {e}")
            return {}

class FAISSVectorDB(VectorDatabase):
    """FAISS vector database implementation for local storage"""
    
    def __init__(self, index_path: Path, vector_size: int = 512):
        """
        Initialize FAISS vector database
        
        Args:
            index_path: Path to store the FAISS index
            vector_size: Size of the embedding vectors
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS not available. Install with: pip install faiss-cpu")
        
        self.index_path = Path(index_path)
        self.vector_size = vector_size
        self.metadata_path = self.index_path.with_suffix('.metadata')
        
        # Create directory if it doesn't exist
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize index and metadata
        self.index = None
        self.id_to_index = {}  # Maps embedding_id to index position
        self.index_to_id = {}  # Maps index position to embedding_id
        self.metadata = {}     # Maps embedding_id to metadata
        
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing index or create new one"""
        try:
            if self.index_path.exists():
                # Load existing index
                self.index = faiss.read_index(str(self.index_path))
                
                # Load metadata
                if self.metadata_path.exists():
                    with open(self.metadata_path, 'rb') as f:
                        data = pickle.load(f)
                        self.id_to_index = data.get('id_to_index', {})
                        self.index_to_id = data.get('index_to_id', {})
                        self.metadata = data.get('metadata', {})
                
                logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
            else:
                # Create new index (using Inner Product for cosine similarity with normalized vectors)
                self.index = faiss.IndexFlatIP(self.vector_size)
                logger.info(f"Created new FAISS index for {self.vector_size}-dim vectors")
                
        except Exception as e:
            logger.error(f"Error loading/creating FAISS index: {e}")
            # Fallback: create new index
            self.index = faiss.IndexFlatIP(self.vector_size)
            self.id_to_index = {}
            self.index_to_id = {}
            self.metadata = {}
    
    def _save_index(self):
        """Save index and metadata to disk"""
        try:
            # Save FAISS index
            faiss.write_index(self.index, str(self.index_path))
            
            # Save metadata
            metadata_data = {
                'id_to_index': self.id_to_index,
                'index_to_id': self.index_to_id,
                'metadata': self.metadata
            }
            
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(metadata_data, f)
                
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
    
    def add_embedding(self, embedding_id: str, embedding: np.ndarray, 
                     metadata: Dict[str, Any] = None) -> bool:
        """Add embedding to FAISS index"""
        try:
            if metadata is None:
                metadata = {}
            
            # Ensure embedding is normalized and correct size
            if len(embedding) != self.vector_size:
                logger.warning(f"Embedding size mismatch: {len(embedding)} vs {self.vector_size}")
                return False
            
            # Normalize embedding for cosine similarity
            embedding_norm = embedding / (np.linalg.norm(embedding) + 1e-7)
            
            # Check if embedding already exists
            if embedding_id in self.id_to_index:
                # Update existing embedding
                index_pos = self.id_to_index[embedding_id]
                # FAISS doesn't support direct updates, so we'll track this for rebuild
                logger.warning(f"Embedding {embedding_id} already exists, skipping update")
                return True
            
            # Add to FAISS index
            self.index.add(embedding_norm.reshape(1, -1).astype(np.float32))
            
            # Update mappings
            index_pos = self.index.ntotal - 1
            self.id_to_index[embedding_id] = index_pos
            self.index_to_id[index_pos] = embedding_id
            self.metadata[embedding_id] = metadata
            
            # Save periodically (every 100 additions)
            if len(self.id_to_index) % 100 == 0:
                self._save_index()
            
            return True
            
        except Exception as e:
            logger.error(f"Error adding embedding to FAISS: {e}")
            return False
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 10,
                      threshold: float = 0.0) -> List[Tuple[str, float, Dict]]:
        """Search for similar embeddings in FAISS"""
        try:
            if self.index.ntotal == 0:
                return []
            
            # Normalize query embedding
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-7)
            
            # Search in FAISS
            k = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(
                query_norm.reshape(1, -1).astype(np.float32), 
                k
            )
            
            # Convert results to standard format
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx == -1:  # FAISS returns -1 for empty slots
                    continue
                
                # Convert inner product back to cosine similarity (0-1 range)
                similarity = (score + 1) / 2
                
                if similarity < threshold:
                    continue
                
                embedding_id = self.index_to_id.get(idx)
                if embedding_id:
                    metadata = self.metadata.get(embedding_id, {})
                    results.append((embedding_id, float(similarity), metadata))
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching in FAISS: {e}")
            return []
    
    def delete_embedding(self, embedding_id: str) -> bool:
        """
        Delete embedding from FAISS (marks for rebuild)
        Note: FAISS doesn't support direct deletion, so we mark it for rebuild
        """
        try:
            if embedding_id in self.id_to_index:
                index_pos = self.id_to_index[embedding_id]
                
                # Remove from mappings
                del self.id_to_index[embedding_id]
                del self.index_to_id[index_pos]
                if embedding_id in self.metadata:
                    del self.metadata[embedding_id]
                
                # Mark for rebuild if too many deletions
                active_count = len(self.id_to_index)
                total_count = self.index.ntotal
                
                if total_count > 0 and active_count / total_count < 0.8:
                    logger.info("Triggering FAISS index rebuild due to fragmentation")
                    self._rebuild_index()
                
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error deleting embedding from FAISS: {e}")
            return False
    
    def _rebuild_index(self):
        """Rebuild FAISS index to remove deleted entries"""
        try:
            if not self.id_to_index:
                # Empty index
                self.index = faiss.IndexFlatIP(self.vector_size)
                self._save_index()
                return
            
            logger.warning("FAISS index rebuild needed but not fully implemented. Consider using Qdrant for better deletion support.")
            
        except Exception as e:
            logger.error(f"Error rebuilding FAISS index: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get FAISS index statistics"""
        try:
            return {
                'total_vectors': self.index.ntotal,
                'active_vectors': len(self.id_to_index),
                'vector_size': self.vector_size,
                'fragmentation_ratio': 1.0 - (len(self.id_to_index) / max(1, self.index.ntotal))
            }
            
        except Exception as e:
            logger.error(f"Error getting FAISS stats: {e}")
            return {}
    
    def save(self):
        """Explicitly save index and metadata"""
        self._save_index()

class VectorDBManager:
    """Factory and manager for vector databases"""
    
    @staticmethod
    def create_vector_db(db_type: str, catalog_path: Path, 
                        catalog_name: str) -> VectorDatabase:
        """
        Create a vector database instance
        
        Args:
            db_type: Type of database ('qdrant' or 'faiss')
            catalog_path: Path to the catalog directory
            catalog_name: Name of the catalog
            
        Returns:
            VectorDatabase instance
        """
        if db_type.lower() == 'qdrant' and QDRANT_AVAILABLE:
            try:
                return QdrantVectorDB(collection_name=f"faces_{catalog_name}")
            except Exception as e:
                logger.warning(f"Could not connect to Qdrant: {e}, falling back to FAISS")
                db_type = 'faiss'
        
        if db_type.lower() == 'faiss' or not QDRANT_AVAILABLE:
            index_path = catalog_path / "embeddings.faiss"
            return FAISSVectorDB(index_path=index_path)
        
        raise ValueError(f"Unsupported vector database type: {db_type}")
    
    @staticmethod
    def get_recommended_db_type() -> str:
        """Get recommended database type based on available libraries"""
        if QDRANT_AVAILABLE:
            return 'qdrant'
        elif FAISS_AVAILABLE:
            return 'faiss'
        else:
            raise ImportError("No vector database libraries available. Install qdrant-client or faiss-cpu")
