"""
Catalog Manager Module

Main orchestrator for face recognition catalogs. Handles catalog creation,
processing, searching, and management with crash-safe operations.
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
import threading
import signal
import sys

from ..config import config_manager, CatalogConfig
from ..core.face_processor import FaceProcessor
from ..database.catalog_db import CatalogDatabase
from ..database.vector_db import VectorDBManager
from ..processing.image_processor import ThumbnailGenerator, BatchImageProcessor, ImageProcessor

logger = logging.getLogger(__name__)

class ProgressTracker:
    """Tracks and reports processing progress"""
    
    def __init__(self, total_items: int, update_interval: int = 10):
        """
        Initialize progress tracker
        
        Args:
            total_items: Total number of items to process
            update_interval: How often to log progress (every N items)
        """
        self.total_items = total_items
        self.processed_items = 0
        self.failed_items = 0
        self.start_time = time.time()
        self.last_update_time = self.start_time
        self.update_interval = update_interval
        self.current_item = ""
        
    def update(self, increment: int = 1, current_item: str = ""):
        """Update progress"""
        self.processed_items += increment
        self.current_item = current_item
        
        # Log progress at intervals
        if (self.processed_items % self.update_interval == 0 or 
            self.processed_items == self.total_items):
            self._log_progress()
    
    def mark_failed(self, increment: int = 1):
        """Mark items as failed"""
        self.failed_items += increment
        self.processed_items += increment
    
    def _log_progress(self):
        """Log current progress"""
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        if self.processed_items > 0:
            avg_time = elapsed / self.processed_items
            remaining_items = self.total_items - self.processed_items
            eta = remaining_items * avg_time
            
            progress_pct = (self.processed_items / self.total_items) * 100
            
            logger.info(
                f"Progress: {self.processed_items}/{self.total_items} ({progress_pct:.1f}%) "
                f"- ETA: {eta/60:.1f}m - Current: {self.current_item}"
            )
            
            if self.failed_items > 0:
                logger.warning(f"Failed items: {self.failed_items}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current progress statistics"""
        elapsed = time.time() - self.start_time
        return {
            'total_items': self.total_items,
            'processed_items': self.processed_items,
            'failed_items': self.failed_items,
            'progress_percent': (self.processed_items / self.total_items) * 100 if self.total_items > 0 else 0,
            'elapsed_time': elapsed,
            'items_per_second': self.processed_items / elapsed if elapsed > 0 else 0,
            'eta_seconds': ((self.total_items - self.processed_items) / (self.processed_items / elapsed)) if self.processed_items > 0 and elapsed > 0 else 0,
            'current_item': self.current_item
        }

class CatalogManager:
    """Main catalog management class"""
    
    def __init__(self, catalog_name: str, base_path: Path = None):
        """
        Initialize catalog manager
        
        Args:
            catalog_name: Name of the catalog
            base_path: Base path for catalogs (uses config default if None)
        """
        self.catalog_name = catalog_name
        self.base_path = base_path or config_manager.catalogs_path
        self.catalog_path = config_manager.get_catalog_path(catalog_name)
        
        # Initialize components
        self.face_processor = None
        self.catalog_db = None
        self.vector_db = None
        self.thumbnail_generator = None
        self.batch_processor = None
        
        # Processing state
        self.is_processing = False
        self.current_session_id = None
        self.stop_requested = False
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.info(f"Catalog manager initialized for: {catalog_name}")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        logger.info(f"Received signal {signum}, requesting stop...")
        self.stop_requested = True
    
    def initialize_catalog(self, disc_path: str = None, force_recreate: bool = False) -> bool:
        """
        Initialize or recreate a catalog
        
        Args:
            disc_path: Path to the disc image (optional)
            force_recreate: Whether to recreate existing catalog
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if catalog already exists
            existing_config = config_manager.get_catalog_config(self.catalog_name)
            
            if existing_config and not force_recreate:
                logger.info(f"Catalog '{self.catalog_name}' already exists")
                return self._load_catalog()
            
            # Create catalog directory structure
            self.catalog_path = config_manager.create_catalog_structure(self.catalog_name)
            
            # Initialize components
            system_config = config_manager.system_config
            
            # Initialize face processor
            self.face_processor = FaceProcessor(
                detection_confidence=system_config.face_detection_confidence,
                use_gpu=system_config.use_gpu
            )
            
            # Initialize database
            self.catalog_db = CatalogDatabase(self.catalog_path)
            
            # Initialize vector database
            db_type = VectorDBManager.get_recommended_db_type()
            self.vector_db = VectorDBManager.create_vector_db(
                db_type, self.catalog_path, self.catalog_name
            )
            
            # Initialize thumbnail generator
            self.thumbnail_generator = ThumbnailGenerator(
                face_size=system_config.thumbnail_size,
                context_size=system_config.context_thumbnail_size
            )
            
            # Initialize batch processor
            self.batch_processor = BatchImageProcessor(
                self.face_processor, self.thumbnail_generator
            )
            
            # Create catalog configuration
            catalog_config = CatalogConfig(
                name=self.catalog_name,
                disc_path=disc_path or "",
                catalog_path=str(self.catalog_path),
                created_date=datetime.now().isoformat(),
                last_updated=datetime.now().isoformat(),
                status="initialized"
            )
            
            # Register catalog
            success = config_manager.register_catalog(catalog_config)
            
            if success:
                logger.info(f"Catalog '{self.catalog_name}' initialized successfully")
                return True
            else:
                logger.error(f"Failed to register catalog '{self.catalog_name}'")
                return False
                
        except Exception as e:
            logger.error(f"Error initializing catalog: {e}")
            return False
    
    def _load_catalog(self) -> bool:
        """Load an existing catalog"""
        try:
            # Load configuration
            catalog_config = config_manager.get_catalog_config(self.catalog_name)
            if not catalog_config:
                logger.error(f"Catalog configuration not found: {self.catalog_name}")
                return False
            
            # Initialize components
            system_config = config_manager.system_config
            
            self.face_processor = FaceProcessor(
                detection_confidence=system_config.face_detection_confidence,
                use_gpu=system_config.use_gpu
            )
            
            self.catalog_db = CatalogDatabase(self.catalog_path)
            
            db_type = VectorDBManager.get_recommended_db_type()
            self.vector_db = VectorDBManager.create_vector_db(
                db_type, self.catalog_path, self.catalog_name
            )
            
            self.thumbnail_generator = ThumbnailGenerator(
                face_size=system_config.thumbnail_size,
                context_size=system_config.context_thumbnail_size
            )
            
            self.batch_processor = BatchImageProcessor(
                self.face_processor, self.thumbnail_generator
            )
            
            logger.info(f"Catalog '{self.catalog_name}' loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading catalog: {e}")
            return False
    
    def process_images_from_path(self, source_path: str, 
                                progress_callback: Callable = None) -> Dict[str, Any]:
        """
        Process all images from a source path (directory or mounted disc)
        
        Args:
            source_path: Path to directory containing images
            progress_callback: Optional callback for progress updates
            
        Returns:
            Processing statistics
        """
        if not self.catalog_db or not self.vector_db:
            if not self._load_catalog():
                raise RuntimeError("Catalog not properly initialized")
        
        try:
            self.is_processing = True
            self.stop_requested = False
            
            # Discover images
            logger.info(f"Discovering images in: {source_path}")
            image_paths = self.batch_processor.discover_images(source_path, recursive=True)
            
            if not image_paths:
                logger.warning(f"No images found in: {source_path}")
                return {'total_images': 0, 'processed_images': 0, 'message': 'No images found'}
            
            # Filter already processed images
            unprocessed_paths = []
            for path in image_paths:
                existing = self.catalog_db.get_image_by_path(path)
                if not existing or existing['status'] != 'completed':
                    unprocessed_paths.append(path)
            
            logger.info(f"Found {len(image_paths)} total images, {len(unprocessed_paths)} unprocessed")
            
            if not unprocessed_paths:
                logger.info("All images already processed")
                return {'total_images': len(image_paths), 'processed_images': len(image_paths), 'message': 'Already processed'}
            
            # Create processing session
            self.current_session_id = self.catalog_db.create_processing_session(len(unprocessed_paths))
            
            # Initialize progress tracker
            progress_tracker = ProgressTracker(len(unprocessed_paths))
            
            # Process images in batches
            batch_size = config_manager.system_config.batch_size
            thumbnails_path = self.catalog_path / "thumbnails"
            
            total_stats = {
                'total_images': len(unprocessed_paths),
                'processed_images': 0,
                'failed_images': 0,
                'total_faces': 0,
                'processing_time': 0.0,
                'errors': []
            }
            
            start_time = time.time()
            
            for i in range(0, len(unprocessed_paths), batch_size):
                if self.stop_requested:
                    logger.info("Processing stopped by user request")
                    break
                
                # Get current batch
                batch_paths = unprocessed_paths[i:i + batch_size]
                
                # Custom progress callback for batch
                def batch_progress(current, total, item):
                    global_current = i + current
                    progress_tracker.update(1, item)
                    
                    # Update session progress
                    self.catalog_db.update_session_progress(
                        self.current_session_id, 
                        global_current, 
                        item
                    )
                    
                    # Call external progress callback
                    if progress_callback:
                        progress_callback(global_current, len(unprocessed_paths), item, progress_tracker.get_stats())
                
                # Process batch
                batch_stats = self.batch_processor.process_image_batch(
                    batch_paths,
                    self.catalog_db,
                    self.vector_db,
                    thumbnails_path,
                    batch_progress
                )
                
                # Accumulate statistics
                total_stats['processed_images'] += batch_stats['processed_images']
                total_stats['failed_images'] += batch_stats['failed_images']
                total_stats['total_faces'] += batch_stats['total_faces']
                total_stats['errors'].extend(batch_stats['errors'])
                
                # Save vector database state periodically
                if hasattr(self.vector_db, 'save'):
                    self.vector_db.save()
                
                logger.info(f"Batch completed: {batch_stats['processed_images']}/{len(batch_paths)} images, {batch_stats['total_faces']} faces")
            
            total_stats['processing_time'] = time.time() - start_time
            
            # Update catalog statistics
            config_manager.update_catalog_stats(
                self.catalog_name,
                total_images=len(image_paths),
                total_faces=total_stats['total_faces'],
                status='completed' if not self.stop_requested else 'partial'
            )
            
            # Close processing session
            session_status = 'completed' if not self.stop_requested else 'interrupted'
            self.catalog_db.close_processing_session(self.current_session_id, session_status)
            
            # Final save
            if hasattr(self.vector_db, 'save'):
                self.vector_db.save()
            
            logger.info(f"Processing completed: {total_stats}")
            return total_stats
            
        except Exception as e:
            logger.error(f"Error during processing: {e}")
            if self.current_session_id:
                self.catalog_db.close_processing_session(self.current_session_id, 'error')
            raise
        finally:
            self.is_processing = False
            self.current_session_id = None
    
    def resume_incomplete_processing(self, progress_callback: Callable = None) -> Dict[str, Any]:
        """Resume any incomplete processing sessions"""
        if not self.catalog_db:
            if not self._load_catalog():
                raise RuntimeError("Catalog not properly initialized")
        
        # Get incomplete sessions
        incomplete_sessions = self.catalog_db.get_incomplete_sessions()
        
        if not incomplete_sessions:
            logger.info("No incomplete sessions found")
            return {'message': 'No incomplete sessions'}
        
        logger.info(f"Found {len(incomplete_sessions)} incomplete sessions")
        
        # For now, just mark them as failed and start fresh
        # In a more sophisticated implementation, you could actually resume
        for session in incomplete_sessions:
            logger.info(f"Marking session {session['id']} as failed")
            self.catalog_db.close_processing_session(session['id'], 'failed')
        
        return {'resumed_sessions': len(incomplete_sessions)}
    
    def search_similar_faces(self, query_image_path: str, top_k: int = 20, 
                           threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Search for faces similar to those in a query image
        
        Args:
            query_image_path: Path to query image
            top_k: Number of top results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of similar faces with metadata
        """
        if not self.face_processor or not self.vector_db:
            if not self._load_catalog():
                raise RuntimeError("Catalog not properly initialized")
        
        try:
            # Process query image
            query_detections, _ = self.face_processor.process_image(query_image_path)
            
            if not query_detections:
                logger.warning(f"No faces detected in query image: {query_image_path}")
                return []
            
            all_results = []
            
            # Search for each detected face
            for i, face_detection in enumerate(query_detections):
                if face_detection.embedding is None:
                    continue
                
                # Search in vector database
                similar_faces = self.vector_db.search_similar(
                    face_detection.embedding, 
                    top_k=top_k, 
                    threshold=threshold
                )
                
                # Enrich results with database information
                for embedding_id, similarity, metadata in similar_faces:
                    # Get face details from catalog database
                    face_info = self._get_face_info_by_embedding_id(embedding_id)
                    
                    if face_info:
                        result = {
                            'query_face_index': i,
                            'similarity_score': similarity,
                            'embedding_id': embedding_id,
                            'face_id': face_info.get('face_id'),
                            'image_path': face_info.get('image_path'),
                            'bbox': face_info.get('bbox'),
                            'confidence': face_info.get('confidence'),
                            'face_thumbnail_path': face_info.get('face_thumbnail_path'),
                            'context_thumbnail_path': face_info.get('context_thumbnail_path')
                        }
                        all_results.append(result)
            
            # Sort by similarity score
            all_results.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            return all_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error searching for similar faces: {e}")
            return []
    
    def _get_face_info_by_embedding_id(self, embedding_id: str) -> Optional[Dict[str, Any]]:
        """Get face information by embedding ID"""
        try:
            # Parse face_id from embedding_id (assuming format "emb_{image_id}_{face_index}")
            if not embedding_id.startswith("emb_"):
                return None
            
            face_id = embedding_id[4:]  # Remove "emb_" prefix
            
            # Query database for face info
            # This is a simplified approach - in practice you'd want a proper index
            with self.catalog_db._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT f.id, f.bbox_x, f.bbox_y, f.bbox_width, f.bbox_height,
                           f.confidence_score, f.face_thumbnail_path, f.context_thumbnail_path,
                           i.file_path
                    FROM faces f
                    JOIN images i ON f.image_id = i.id
                    WHERE f.embedding_id = ?
                """, (embedding_id,))
                
                row = cursor.fetchone()
                if row:
                    return {
                        'face_id': row[0],
                        'bbox': (row[1], row[2], row[3], row[4]),
                        'confidence': row[5],
                        'face_thumbnail_path': row[6],
                        'context_thumbnail_path': row[7],
                        'image_path': row[8]
                    }
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting face info: {e}")
            return None
    
    def get_catalog_statistics(self) -> Dict[str, Any]:
        """Get comprehensive catalog statistics"""
        if not self.catalog_db:
            if not self._load_catalog():
                return {}
        
        try:
            # Get database stats
            db_stats = self.catalog_db.get_catalog_stats()
            
            # Get vector database stats
            vector_stats = self.vector_db.get_stats() if self.vector_db else {}
            
            # Get face processor stats
            processor_stats = self.face_processor.get_stats() if self.face_processor else {}
            
            # Combine all statistics
            stats = {
                'catalog_name': self.catalog_name,
                'catalog_path': str(self.catalog_path),
                **db_stats,
                'vector_db': vector_stats,
                'processing': processor_stats,
                'last_updated': datetime.now().isoformat()
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting catalog statistics: {e}")
            return {}
    
    def compare_with_catalog(self, other_catalog_name: str, 
                           similarity_threshold: float = 0.85) -> List[Dict[str, Any]]:
        """
        Compare faces in this catalog with another catalog
        
        Args:
            other_catalog_name: Name of the other catalog
            similarity_threshold: Minimum similarity for matches
            
        Returns:
            List of matching faces between catalogs
        """
        # This would require loading both catalogs and comparing embeddings
        # Implementation would be similar to search_similar_faces but across catalogs
        logger.info(f"Cross-catalog comparison not yet implemented: {self.catalog_name} vs {other_catalog_name}")
        return []
    
    def export_catalog_data(self, export_path: str, include_thumbnails: bool = True) -> bool:
        """
        Export catalog data for backup or sharing
        
        Args:
            export_path: Path to save export
            include_thumbnails: Whether to include thumbnail images
            
        Returns:
            True if successful
        """
        try:
            export_data = {
                'catalog_name': self.catalog_name,
                'export_date': datetime.now().isoformat(),
                'statistics': self.get_catalog_statistics(),
                'config': config_manager.get_catalog_config(self.catalog_name)._asdict() if config_manager.get_catalog_config(self.catalog_name) else None
            }
            
            # Save export data
            with open(export_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            logger.info(f"Catalog data exported to: {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting catalog: {e}")
            return False
    
    def cleanup_catalog(self):
        """Clean up catalog resources and optimize databases"""
        try:
            if self.catalog_db:
                self.catalog_db.cleanup_orphaned_records()
            
            if self.vector_db and hasattr(self.vector_db, 'save'):
                self.vector_db.save()
            
            if self.face_processor:
                self.face_processor.cleanup()
            
            logger.info(f"Catalog '{self.catalog_name}' cleaned up successfully")
            
        except Exception as e:
            logger.error(f"Error during catalog cleanup: {e}")
    
    def delete_catalog(self, confirm: bool = False) -> bool:
        """
        Delete the entire catalog (dangerous operation)
        
        Args:
            confirm: Must be True to actually delete
            
        Returns:
            True if deleted successfully
        """
        if not confirm:
            logger.warning("Catalog deletion requires explicit confirmation")
            return False
        
        try:
            # Close any active processing
            self.stop_requested = True
            
            # Cleanup resources
            self.cleanup_catalog()
            
            # Remove from master index
            # This would require implementing removal in config_manager
            
            # Remove catalog directory
            import shutil
            if self.catalog_path.exists():
                shutil.rmtree(self.catalog_path)
            
            logger.info(f"Catalog '{self.catalog_name}' deleted successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting catalog: {e}")
            return False
