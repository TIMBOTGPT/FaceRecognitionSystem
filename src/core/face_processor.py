"""
Face Detection and Recognition Module

This module provides face detection, embedding generation, and comparison
functionality optimized for macOS M1 hardware.

Uses MediaPipe for detection and InsightFace for embeddings.
"""

import cv2
import numpy as np
import mediapipe as mp
import torch
import logging
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from pathlib import Path
import time

try:
    import insightface
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    logging.warning("InsightFace not available, using fallback methods")

logger = logging.getLogger(__name__)

@dataclass
class FaceDetection:
    """Represents a detected face with metadata"""
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    landmarks: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    quality_score: float = 0.0

@dataclass
class ProcessingStats:
    """Statistics for face processing operations"""
    images_processed: int = 0
    faces_detected: int = 0
    processing_time: float = 0.0
    average_time_per_image: float = 0.0
    average_faces_per_image: float = 0.0

class FaceProcessor:
    """Main face processing class optimized for M1"""
    
    def __init__(self, 
                 detection_confidence: float = 0.7,
                 use_gpu: bool = True):
        """
        Initialize the face processor
        
        Args:
            detection_confidence: Minimum confidence for face detection
            use_gpu: Whether to use GPU acceleration (M1 Neural Engine)
        """
        self.detection_confidence = detection_confidence
        self.use_gpu = use_gpu
        self.stats = ProcessingStats()
        
        # Initialize MediaPipe face detection
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Configure for optimal M1 performance
        self.face_detector = self.mp_face_detection.FaceDetection(
            model_selection=1,  # Full range model (0-1, 1 is better for close faces)
            min_detection_confidence=detection_confidence
        )
        
        # Initialize InsightFace for embeddings if available
        self.face_analyzer = None
        if INSIGHTFACE_AVAILABLE:
            try:
                self.face_analyzer = insightface.app.FaceAnalysis(
                    providers=['CPUExecutionProvider']  # M1 optimized
                )
                self.face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
                logger.info("InsightFace initialized successfully")
            except Exception as e:
                logger.warning(f"Could not initialize InsightFace: {e}")
                self.face_analyzer = None
        
        # Fallback: Initialize PyTorch model for embeddings
        self.torch_device = self._get_optimal_device()
        logger.info(f"Face processor initialized with device: {self.torch_device}")
    
    def _get_optimal_device(self) -> str:
        """Get the optimal device for M1"""
        if self.use_gpu and torch.backends.mps.is_available():
            return "mps"  # M1 Metal Performance Shaders
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
        aspect_ratio = w / h if h > 0 else 0
        ideal_ratio = 1.0  # Square faces are ideal
        ratio_score = max(0, 1 - abs(aspect_ratio - ideal_ratio))
        
        # Combine scores with weights
        quality_score = (
            confidence * 0.4 +
            size_score * 0.3 +
            position_score * 0.2 +
            ratio_score * 0.1
        )
        
        return min(1.0, max(0.0, quality_score))
    
    def process_image(self, image_path: str) -> Tuple[List[FaceDetection], Dict[str, Any]]:
        """
        Process a single image to detect faces and generate embeddings
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (face_detections, metadata)
        """
        start_time = time.time()
        metadata = {
            'image_path': image_path,
            'processing_time': 0.0,
            'face_count': 0,
            'error': None
        }
        
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            metadata['image_size'] = image.shape[:2]
            
            # Detect faces
            face_detections = self.detect_faces(image)
            metadata['face_count'] = len(face_detections)
            
            # Generate embeddings for each face
            for i, face_det in enumerate(face_detections):
                embedding = self.generate_embedding(image, face_det)
                if embedding is not None:
                    face_det.embedding = embedding
                else:
                    logger.warning(f"Failed to generate embedding for face {i} in {image_path}")
            
            # Update statistics
            self.stats.images_processed += 1
            self.stats.faces_detected += len(face_detections)
            
            processing_time = time.time() - start_time
            metadata['processing_time'] = processing_time
            self.stats.processing_time += processing_time
            
            # Update averages
            if self.stats.images_processed > 0:
                self.stats.average_time_per_image = self.stats.processing_time / self.stats.images_processed
                self.stats.average_faces_per_image = self.stats.faces_detected / self.stats.images_processed
            
            return face_detections, metadata
            
        except Exception as e:
            error_msg = f"Error processing image {image_path}: {e}"
            logger.error(error_msg)
            metadata['error'] = str(e)
            metadata['processing_time'] = time.time() - start_time
            return [], metadata
    
    def compare_embeddings(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compare two face embeddings using cosine similarity
        
        Args:
            embedding1: First face embedding
            embedding2: Second face embedding
            
        Returns:
            Similarity score between 0 and 1 (higher = more similar)
        """
        try:
            # Ensure embeddings are normalized
            emb1_norm = embedding1 / (np.linalg.norm(embedding1) + 1e-7)
            emb2_norm = embedding2 / (np.linalg.norm(embedding2) + 1e-7)
            
            # Calculate cosine similarity
            similarity = np.dot(emb1_norm, emb2_norm)
            
            # Convert to 0-1 range (cosine similarity is -1 to 1)
            similarity = (similarity + 1) / 2
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error comparing embeddings: {e}")
            return 0.0
    
    def batch_compare_embeddings(self, query_embedding: np.ndarray, 
                                embeddings: List[np.ndarray]) -> List[float]:
        """
        Compare one embedding against a batch of embeddings efficiently
        
        Args:
            query_embedding: Query face embedding
            embeddings: List of embeddings to compare against
            
        Returns:
            List of similarity scores
        """
        try:
            if not embeddings:
                return []
            
            # Stack embeddings into matrix for vectorized computation
            embeddings_matrix = np.vstack(embeddings)
            
            # Normalize all embeddings
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-7)
            embeddings_norm = embeddings_matrix / (np.linalg.norm(embeddings_matrix, axis=1, keepdims=True) + 1e-7)
            
            # Vectorized cosine similarity
            similarities = np.dot(embeddings_norm, query_norm)
            
            # Convert to 0-1 range
            similarities = (similarities + 1) / 2
            
            return similarities.tolist()
            
        except Exception as e:
            logger.error(f"Error in batch embedding comparison: {e}")
            return [0.0] * len(embeddings)
    
    def get_stats(self) -> ProcessingStats:
        """Get current processing statistics"""
        return self.stats
    
    def reset_stats(self):
        """Reset processing statistics"""
        self.stats = ProcessingStats()
    
    def extract_face_crop(self, image: np.ndarray, face_detection: FaceDetection, 
                         padding: float = 0.2) -> Optional[np.ndarray]:
        """
        Extract and crop a face from an image with optional padding
        
        Args:
            image: Original image
            face_detection: FaceDetection with bbox
            padding: Padding around face (0.2 = 20% padding)
            
        Returns:
            Cropped face image or None if extraction fails
        """
        try:
            x, y, w, h = face_detection.bbox
            height, width = image.shape[:2]
            
            # Calculate padding
            pad_w = int(w * padding)
            pad_h = int(h * padding)
            
            # Expand bbox with padding
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(width, x + w + pad_w)
            y2 = min(height, y + h + pad_h)
            
            # Extract face crop
            face_crop = image[y1:y2, x1:x2]
            
            return face_crop if face_crop.size > 0 else None
            
        except Exception as e:
            logger.error(f"Error extracting face crop: {e}")
            return None
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if hasattr(self, 'face_detector'):
                self.face_detector.close()
            logger.info("Face processor cleaned up successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
