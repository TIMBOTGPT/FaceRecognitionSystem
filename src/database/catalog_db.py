"""
Database Management Module

Handles SQLite and vector database operations for the facial recognition system.
Provides crash-safe operations with transaction management and recovery.
"""

import sqlite3
import numpy as np
import json
import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
import pickle
import threading

from ..core.face_processor import FaceDetection

logger = logging.getLogger(__name__)

class CatalogDatabase:
    """Manages a single catalog's SQLite database"""
    
    def __init__(self, catalog_path: Path):
        """
        Initialize catalog database
        
        Args:
            catalog_path: Path to the catalog directory
        """
        self.catalog_path = Path(catalog_path)
        self.db_path = self.catalog_path / "faces.db"
        self.lock = threading.Lock()
        
        # Ensure catalog directory exists
        self.catalog_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_database()
    
    def _init_database(self):
        """Initialize the catalog database schema"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Enable WAL mode for better concurrency and crash safety
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA temp_store=MEMORY")
                conn.execute("PRAGMA mmap_size=268435456")  # 256MB
                
                cursor = conn.cursor()
                
                # Images table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        file_path TEXT UNIQUE NOT NULL,
                        file_name TEXT NOT NULL,
                        file_size INTEGER,
                        width INTEGER,
                        height INTEGER,
                        created_date TEXT NOT NULL,
                        processed_date TEXT,
                        face_count INTEGER DEFAULT 0,
                        processing_time REAL DEFAULT 0.0,
                        status TEXT DEFAULT 'pending'
                    )
                """)
                
                # Faces table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS faces (
                        id TEXT PRIMARY KEY,
                        image_id INTEGER NOT NULL,
                        bbox_x INTEGER NOT NULL,
                        bbox_y INTEGER NOT NULL,
                        bbox_width INTEGER NOT NULL,
                        bbox_height INTEGER NOT NULL,
                        confidence_score REAL NOT NULL,
                        quality_score REAL DEFAULT 0.0,
                        embedding_id TEXT UNIQUE,
                        face_thumbnail_path TEXT,
                        context_thumbnail_path TEXT,
                        created_date TEXT NOT NULL,
                        FOREIGN KEY (image_id) REFERENCES images (id) ON DELETE CASCADE
                    )
                """)
                
                # Processing sessions for crash recovery
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS processing_sessions (
                        id TEXT PRIMARY KEY,
                        start_time TEXT NOT NULL,
                        end_time TEXT,
                        total_images INTEGER DEFAULT 0,
                        processed_images INTEGER DEFAULT 0,
                        failed_images INTEGER DEFAULT 0,
                        current_image_path TEXT,
                        status TEXT DEFAULT 'active',
                        last_checkpoint TEXT
                    )
                """)
                
                # Processing queue for resumable operations
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS processing_queue (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_path TEXT NOT NULL,
                        status TEXT DEFAULT 'pending',
                        retry_count INTEGER DEFAULT 0,
                        error_message TEXT,
                        session_id TEXT,
                        priority INTEGER DEFAULT 0,
                        FOREIGN KEY (session_id) REFERENCES processing_sessions (id)
                    )
                """)
                
                # Create indexes for better performance
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_status ON images(status)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_processed_date ON images(processed_date)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_faces_confidence ON faces(confidence_score)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_queue_status ON processing_queue(status)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_queue_session ON processing_queue(session_id)")
                
                conn.commit()
                logger.info(f"Database initialized: {self.db_path}")
                
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
            raise
    
    def create_processing_session(self, total_images: int = 0) -> str:
        """
        Create a new processing session for crash recovery
        
        Args:
            total_images: Total number of images to process
            
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO processing_sessions 
                    (id, start_time, total_images, status)
                    VALUES (?, ?, ?, 'active')
                """, (session_id, datetime.now().isoformat(), total_images))
                conn.commit()
                
            logger.info(f"Created processing session: {session_id}")
            return session_id
            
        except Exception as e:
            logger.error(f"Error creating processing session: {e}")
            raise
    
    def update_session_progress(self, session_id: str, processed_images: int, 
                              current_image_path: str = None, failed_images: int = None):
        """Update processing session progress"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                updates = ["processed_images = ?", "last_checkpoint = ?"]
                values = [processed_images, datetime.now().isoformat()]
                
                if current_image_path:
                    updates.append("current_image_path = ?")
                    values.append(current_image_path)
                
                if failed_images is not None:
                    updates.append("failed_images = ?")
                    values.append(failed_images)
                
                values.append(session_id)
                
                query = f"UPDATE processing_sessions SET {', '.join(updates)} WHERE id = ?"
                cursor.execute(query, values)
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error updating session progress: {e}")
    
    def close_processing_session(self, session_id: str, status: str = 'completed'):
        """Close a processing session"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE processing_sessions 
                    SET end_time = ?, status = ?
                    WHERE id = ?
                """, (datetime.now().isoformat(), status, session_id))
                conn.commit()
                
            logger.info(f"Closed processing session {session_id} with status: {status}")
            
        except Exception as e:
            logger.error(f"Error closing processing session: {e}")
    
    def get_incomplete_sessions(self) -> List[Dict[str, Any]]:
        """Get list of incomplete processing sessions for recovery"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, start_time, total_images, processed_images, 
                           failed_images, current_image_path, last_checkpoint
                    FROM processing_sessions 
                    WHERE status = 'active'
                    ORDER BY start_time DESC
                """)
                
                sessions = []
                for row in cursor.fetchall():
                    sessions.append({
                        'id': row[0],
                        'start_time': row[1],
                        'total_images': row[2],
                        'processed_images': row[3],
                        'failed_images': row[4],
                        'current_image_path': row[5],
                        'last_checkpoint': row[6]
                    })
                
                return sessions
                
        except Exception as e:
            logger.error(f"Error getting incomplete sessions: {e}")
            return []
    
    def add_image(self, file_path: str, file_size: int = None, 
                  width: int = None, height: int = None) -> int:
        """
        Add an image record to the database
        
        Args:
            file_path: Path to the image file
            file_size: Size of the file in bytes
            width: Image width in pixels
            height: Image height in pixels
            
        Returns:
            Image ID
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                file_name = Path(file_path).name
                created_date = datetime.now().isoformat()
                
                cursor.execute("""
                    INSERT OR REPLACE INTO images 
                    (file_path, file_name, file_size, width, height, created_date)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (file_path, file_name, file_size, width, height, created_date))
                
                image_id = cursor.lastrowid
                conn.commit()
                
                return image_id
                
        except Exception as e:
            logger.error(f"Error adding image: {e}")
            raise
    
    def update_image_processed(self, image_id: int, face_count: int, 
                             processing_time: float, status: str = 'completed'):
        """Update image processing status"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE images 
                    SET face_count = ?, processing_time = ?, 
                        processed_date = ?, status = ?
                    WHERE id = ?
                """, (face_count, processing_time, datetime.now().isoformat(), 
                      status, image_id))
                conn.commit()
                
        except Exception as e:
            logger.error(f"Error updating image processed status: {e}")
    
    def add_face(self, image_id: int, face_detection: FaceDetection, 
                 embedding_id: str = None, face_thumbnail_path: str = None,
                 context_thumbnail_path: str = None) -> str:
        """
        Add a face record to the database
        
        Args:
            image_id: ID of the parent image
            face_detection: FaceDetection object
            embedding_id: ID for the embedding in vector database
            face_thumbnail_path: Path to face thumbnail
            context_thumbnail_path: Path to context thumbnail
            
        Returns:
            Face ID
        """
        try:
            face_id = str(uuid.uuid4())
            x, y, w, h = face_detection.bbox
            
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO faces 
                    (id, image_id, bbox_x, bbox_y, bbox_width, bbox_height,
                     confidence_score, quality_score, embedding_id,
                     face_thumbnail_path, context_thumbnail_path, created_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (face_id, image_id, x, y, w, h, 
                      face_detection.confidence, face_detection.quality_score,
                      embedding_id, face_thumbnail_path, context_thumbnail_path,
                      datetime.now().isoformat()))
                conn.commit()
                
            return face_id
            
        except Exception as e:
            logger.error(f"Error adding face: {e}")
            raise
    
    def get_image_by_path(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Get image record by file path"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, file_path, file_name, file_size, width, height,
                           created_date, processed_date, face_count, processing_time, status
                    FROM images WHERE file_path = ?
                """, (file_path,))
                
                row = cursor.fetchone()
                if row:
                    return {
                        'id': row[0], 'file_path': row[1], 'file_name': row[2],
                        'file_size': row[3], 'width': row[4], 'height': row[5],
                        'created_date': row[6], 'processed_date': row[7],
                        'face_count': row[8], 'processing_time': row[9], 'status': row[10]
                    }
                return None
                
        except Exception as e:
            logger.error(f"Error getting image by path: {e}")
            return None
    
    def get_faces_by_image(self, image_id: int) -> List[Dict[str, Any]]:
        """Get all faces for an image"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, bbox_x, bbox_y, bbox_width, bbox_height,
                           confidence_score, quality_score, embedding_id,
                           face_thumbnail_path, context_thumbnail_path, created_date
                    FROM faces WHERE image_id = ?
                    ORDER BY confidence_score DESC
                """, (image_id,))
                
                faces = []
                for row in cursor.fetchall():
                    faces.append({
                        'id': row[0], 'bbox': (row[1], row[2], row[3], row[4]),
                        'confidence_score': row[5], 'quality_score': row[6],
                        'embedding_id': row[7], 'face_thumbnail_path': row[8],
                        'context_thumbnail_path': row[9], 'created_date': row[10]
                    })
                
                return faces
                
        except Exception as e:
            logger.error(f"Error getting faces by image: {e}")
            return []
    
    def get_all_embeddings(self) -> List[Tuple[str, str]]:
        """Get all embedding IDs and their corresponding face IDs"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, embedding_id 
                    FROM faces 
                    WHERE embedding_id IS NOT NULL
                    ORDER BY created_date
                """)
                
                return [(row[0], row[1]) for row in cursor.fetchall()]
                
        except Exception as e:
            logger.error(f"Error getting all embeddings: {e}")
            return []
    
    def get_catalog_stats(self) -> Dict[str, Any]:
        """Get catalog statistics"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Image statistics
                cursor.execute("SELECT COUNT(*), AVG(processing_time) FROM images WHERE status = 'completed'")
                img_stats = cursor.fetchone()
                
                # Face statistics
                cursor.execute("SELECT COUNT(*), AVG(confidence_score), AVG(quality_score) FROM faces")
                face_stats = cursor.fetchone()
                
                # Processing status
                cursor.execute("SELECT status, COUNT(*) FROM images GROUP BY status")
                status_counts = dict(cursor.fetchall())
                
                return {
                    'total_images': img_stats[0] or 0,
                    'avg_processing_time': img_stats[1] or 0.0,
                    'total_faces': face_stats[0] or 0,
                    'avg_confidence': face_stats[1] or 0.0,
                    'avg_quality': face_stats[2] or 0.0,
                    'status_counts': status_counts
                }
                
        except Exception as e:
            logger.error(f"Error getting catalog stats: {e}")
            return {}
    
    def search_faces(self, min_confidence: float = 0.5, min_quality: float = 0.0,
                    limit: int = 1000) -> List[Dict[str, Any]]:
        """Search faces with filters"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT f.id, f.bbox_x, f.bbox_y, f.bbox_width, f.bbox_height,
                           f.confidence_score, f.quality_score, f.embedding_id,
                           f.face_thumbnail_path, f.context_thumbnail_path,
                           i.file_path, i.file_name
                    FROM faces f
                    JOIN images i ON f.image_id = i.id
                    WHERE f.confidence_score >= ? AND f.quality_score >= ?
                    ORDER BY f.confidence_score DESC, f.quality_score DESC
                    LIMIT ?
                """, (min_confidence, min_quality, limit))
                
                faces = []
                for row in cursor.fetchall():
                    faces.append({
                        'face_id': row[0],
                        'bbox': (row[1], row[2], row[3], row[4]),
                        'confidence_score': row[5],
                        'quality_score': row[6],
                        'embedding_id': row[7],
                        'face_thumbnail_path': row[8],
                        'context_thumbnail_path': row[9],
                        'image_path': row[10],
                        'image_name': row[11]
                    })
                
                return faces
                
        except Exception as e:
            logger.error(f"Error searching faces: {e}")
            return []
    
    def cleanup_orphaned_records(self):
        """Clean up orphaned records and optimize database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Remove faces with no corresponding images
                cursor.execute("""
                    DELETE FROM faces 
                    WHERE image_id NOT IN (SELECT id FROM images)
                """)
                
                # Remove old completed sessions (keep last 10)
                cursor.execute("""
                    DELETE FROM processing_sessions 
                    WHERE status = 'completed' AND id NOT IN (
                        SELECT id FROM processing_sessions 
                        WHERE status = 'completed'
                        ORDER BY end_time DESC 
                        LIMIT 10
                    )
                """)
                
                # Vacuum database
                cursor.execute("VACUUM")
                
                conn.commit()
                logger.info("Database cleanup completed")
                
        except Exception as e:
            logger.error(f"Error during database cleanup: {e}")
    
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
            
            # Get all current embeddings
            embeddings = []
            embedding_ids = []
            
            for embedding_id, old_index in self.id_to_index.items():
                # Note: We can't easily extract vectors from FAISS, 
                # so this is a limitation. In practice, you'd want to 
                # store original embeddings separately for rebuilds.
                pass
            
            logger.warning("FAISS index rebuild needed but not implemented. Consider using Qdrant for better deletion support.")
            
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
