"""
Image Processing and Thumbnail Generation Module

Handles image loading, face crop extraction, and thumbnail generation
optimized for macOS M1 hardware.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import logging
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import os
import time

from ..core.face_processor import FaceDetection

logger = logging.getLogger(__name__)

class ThumbnailGenerator:
    """Generates optimized thumbnails for faces and context images"""
    
    def __init__(self, 
                 face_size: int = 128,
                 context_size: int = 256,
                 quality: int = 85):
        """
        Initialize thumbnail generator
        
        Args:
            face_size: Size for face thumbnails (square)
            context_size: Size for context thumbnails (square)
            quality: JPEG quality for thumbnails (1-100)
        """
        self.face_size = face_size
        self.context_size = context_size
        self.quality = quality
    
    def generate_face_thumbnail(self, image: np.ndarray, face_detection: FaceDetection,
                               output_path: str, padding: float = 0.2) -> bool:
        """
        Generate a thumbnail of the detected face
        
        Args:
            image: Original image (BGR format)
            face_detection: FaceDetection object with bbox
            output_path: Path to save the thumbnail
            padding: Padding around face (0.2 = 20% padding)
            
        Returns:
            True if successful, False otherwise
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
            
            # Extract face region
            face_crop = image[y1:y2, x1:x2]
            
            if face_crop.size == 0:
                logger.warning("Empty face crop, skipping thumbnail generation")
                return False
            
            # Convert BGR to RGB for PIL
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_rgb)
            
            # Resize to target size maintaining aspect ratio
            pil_image.thumbnail((self.face_size, self.face_size), Image.Resampling.LANCZOS)
            
            # Create square thumbnail with padding if needed
            thumbnail = Image.new('RGB', (self.face_size, self.face_size), (128, 128, 128))
            
            # Center the face in the square
            x_offset = (self.face_size - pil_image.width) // 2
            y_offset = (self.face_size - pil_image.height) // 2
            thumbnail.paste(pil_image, (x_offset, y_offset))
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save as WebP for better compression on M1
            if output_path.lower().endswith('.webp'):
                thumbnail.save(output_path, 'WebP', quality=self.quality, method=6)
            else:
                thumbnail.save(output_path, 'JPEG', quality=self.quality, optimize=True)
            
            return True
            
        except Exception as e:
            logger.error(f"Error generating face thumbnail: {e}")
            return False
    
    def generate_context_thumbnail(self, image: np.ndarray, face_detection: FaceDetection,
                                  output_path: str) -> bool:
        """
        Generate a context thumbnail showing the face location in the image
        
        Args:
            image: Original image (BGR format)
            face_detection: FaceDetection object with bbox
            output_path: Path to save the thumbnail
            
        Returns:
            True if successful, False otherwise
        """
        try:
            height, width = image.shape[:2]
            
            # Convert to RGB for PIL
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            
            # Resize image to context size maintaining aspect ratio
            pil_image.thumbnail((self.context_size, self.context_size), Image.Resampling.LANCZOS)
            
            # Calculate scale factor for bbox adjustment
            scale_x = pil_image.width / width
            scale_y = pil_image.height / height
            
            # Create context image with padding
            context = Image.new('RGB', (self.context_size, self.context_size), (64, 64, 64))
            
            # Center the image
            x_offset = (self.context_size - pil_image.width) // 2
            y_offset = (self.context_size - pil_image.height) // 2
            context.paste(pil_image, (x_offset, y_offset))
            
            # Draw face bounding box
            draw = ImageDraw.Draw(context)
            
            # Adjust bbox coordinates for the thumbnail
            x, y, w, h = face_detection.bbox
            bbox_x1 = int((x * scale_x) + x_offset)
            bbox_y1 = int((y * scale_y) + y_offset)
            bbox_x2 = int(((x + w) * scale_x) + x_offset)
            bbox_y2 = int(((y + h) * scale_y) + y_offset)
            
            # Draw rectangle around face
            draw.rectangle([bbox_x1, bbox_y1, bbox_x2, bbox_y2], 
                          outline='red', width=2)
            
            # Add confidence score text
            try:
                # Try to use a system font
                font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
            except:
                font = ImageFont.load_default()
            
            confidence_text = f"{face_detection.confidence:.2f}"
            draw.text((bbox_x1, bbox_y1 - 15), confidence_text, 
                     fill='red', font=font)
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save thumbnail
            if output_path.lower().endswith('.webp'):
                context.save(output_path, 'WebP', quality=self.quality, method=6)
            else:
                context.save(output_path, 'JPEG', quality=self.quality, optimize=True)
            
            return True
            
        except Exception as e:
            logger.error(f"Error generating context thumbnail: {e}")
            return False
    
    def generate_comparison_thumbnail(self, images_and_faces: List[Tuple[np.ndarray, FaceDetection]],
                                    output_path: str, max_faces: int = 4) -> bool:
        """
        Generate a comparison thumbnail showing multiple similar faces
        
        Args:
            images_and_faces: List of (image, face_detection) tuples
            output_path: Path to save the comparison thumbnail
            max_faces: Maximum number of faces to include
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not images_and_faces:
                return False
            
            # Limit to max_faces
            faces_to_process = images_and_faces[:max_faces]
            
            # Calculate grid layout
            num_faces = len(faces_to_process)
            if num_faces == 1:
                grid_w, grid_h = 1, 1
            elif num_faces <= 4:
                grid_w, grid_h = 2, 2
            elif num_faces <= 9:
                grid_w, grid_h = 3, 3
            else:
                grid_w, grid_h = 4, 4
            
            # Calculate thumbnail size for each face
            thumb_size = self.context_size // max(grid_w, grid_h)
            
            # Create comparison image
            comparison = Image.new('RGB', (self.context_size, self.context_size), (32, 32, 32))
            
            for i, (image, face_detection) in enumerate(faces_to_process):
                if i >= grid_w * grid_h:
                    break
                
                # Extract face crop
                x, y, w, h = face_detection.bbox
                face_crop = image[y:y+h, x:x+w]
                
                if face_crop.size == 0:
                    continue
                
                # Convert and resize
                face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                face_pil = Image.fromarray(face_rgb)
                face_pil.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                
                # Calculate position in grid
                grid_x = i % grid_w
                grid_y = i // grid_w
                
                pos_x = grid_x * thumb_size
                pos_y = grid_y * thumb_size
                
                # Paste face into comparison
                comparison.paste(face_pil, (pos_x, pos_y))
                
                # Add border
                draw = ImageDraw.Draw(comparison)
                draw.rectangle([pos_x, pos_y, pos_x + face_pil.width, pos_y + face_pil.height],
                              outline='white', width=1)
            
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save comparison thumbnail
            if output_path.lower().endswith('.webp'):
                comparison.save(output_path, 'WebP', quality=self.quality, method=6)
            else:
                comparison.save(output_path, 'JPEG', quality=self.quality, optimize=True)
            
            return True
            
        except Exception as e:
            logger.error(f"Error generating comparison thumbnail: {e}")
            return False

class ImageProcessor:
    """Handles image loading and validation"""
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp'}
    
    @staticmethod
    def is_supported_image(file_path: str) -> bool:
        """Check if file is a supported image format"""
        return Path(file_path).suffix.lower() in ImageProcessor.SUPPORTED_FORMATS
    
    @staticmethod
    def load_image(file_path: str) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """
        Load an image file and return image data with metadata
        
        Args:
            file_path: Path to the image file
            
        Returns:
            Tuple of (image_array, metadata) or None if failed
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Image file not found: {file_path}")
            
            if not ImageProcessor.is_supported_image(file_path):
                raise ValueError(f"Unsupported image format: {file_path}")
            
            # Load image with OpenCV
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError(f"Could not load image: {file_path}")
            
            # Get image metadata
            height, width, channels = image.shape
            file_size = os.path.getsize(file_path)
            
            metadata = {
                'width': width,
                'height': height,
                'channels': channels,
                'file_size': file_size,
                'format': Path(file_path).suffix.lower()
            }
            
            return image, metadata
            
        except Exception as e:
            logger.error(f"Error loading image {file_path}: {e}")
            return None
    
    @staticmethod
    def validate_image_quality(image: np.ndarray, min_size: int = 100) -> Dict[str, Any]:
        """
        Validate image quality for face recognition
        
        Args:
            image: Image array
            min_size: Minimum width/height for processing
            
        Returns:
            Dictionary with quality metrics
        """
        height, width = image.shape[:2]
        
        # Size check
        size_ok = width >= min_size and height >= min_size
        
        # Blur detection using Laplacian variance
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_ok = blur_score > 100  # Threshold for acceptable sharpness
        
        # Brightness check
        brightness = np.mean(gray)
        brightness_ok = 50 < brightness < 200  # Avoid too dark or too bright
        
        # Contrast check
        contrast = np.std(gray)
        contrast_ok = contrast > 30  # Minimum contrast
        
        return {
            'size_ok': size_ok,
            'blur_ok': blur_ok,
            'brightness_ok': brightness_ok,
            'contrast_ok': contrast_ok,
            'blur_score': float(blur_score),
            'brightness': float(brightness),
            'contrast': float(contrast),
            'overall_ok': size_ok and blur_ok and brightness_ok and contrast_ok
        }
    
    @staticmethod
    def extract_exif_data(file_path: str) -> Dict[str, Any]:
        """
        Extract EXIF data from image file
        
        Args:
            file_path: Path to the image file
            
        Returns:
            Dictionary with EXIF data
        """
        try:
            from PIL import Image
            from PIL.ExifTags import TAGS
            
            with Image.open(file_path) as img:
                exif_data = {}
                
                if hasattr(img, '_getexif') and img._getexif() is not None:
                    exif = img._getexif()
                    
                    for tag_id, value in exif.items():
                        tag = TAGS.get(tag_id, tag_id)
                        exif_data[tag] = value
                
                return exif_data
                
        except Exception as e:
            logger.debug(f"Could not extract EXIF data from {file_path}: {e}")
            return {}

class BatchImageProcessor:
    """Handles batch processing of images with progress tracking"""
    
    def __init__(self, face_processor, thumbnail_generator: ThumbnailGenerator):
        """
        Initialize batch processor
        
        Args:
            face_processor: FaceProcessor instance
            thumbnail_generator: ThumbnailGenerator instance
        """
        self.face_processor = face_processor
        self.thumbnail_generator = thumbnail_generator
        
    def discover_images(self, root_path: str, recursive: bool = True) -> List[str]:
        """
        Discover all supported images in a directory
        
        Args:
            root_path: Root directory to search
            recursive: Whether to search subdirectories
            
        Returns:
            List of image file paths
        """
        image_paths = []
        root_path = Path(root_path)
        
        try:
            if recursive:
                pattern = "**/*"
            else:
                pattern = "*"
            
            for file_path in root_path.glob(pattern):
                if file_path.is_file() and ImageProcessor.is_supported_image(str(file_path)):
                    image_paths.append(str(file_path))
            
            logger.info(f"Discovered {len(image_paths)} images in {root_path}")
            return sorted(image_paths)
            
        except Exception as e:
            logger.error(f"Error discovering images in {root_path}: {e}")
            return []
    
    def process_image_batch(self, image_paths: List[str], 
                           catalog_db, vector_db,
                           thumbnails_path: Path,
                           progress_callback=None) -> Dict[str, Any]:
        """
        Process a batch of images
        
        Args:
            image_paths: List of image file paths
            catalog_db: CatalogDatabase instance
            vector_db: VectorDatabase instance
            thumbnails_path: Path to store thumbnails
            progress_callback: Optional callback for progress updates
            
        Returns:
            Processing statistics
        """
        stats = {
            'total_images': len(image_paths),
            'processed_images': 0,
            'failed_images': 0,
            'total_faces': 0,
            'processing_time': 0.0,
            'errors': []
        }
        
        start_time = time.time()
        
        for i, image_path in enumerate(image_paths):
            try:
                # Progress callback
                if progress_callback:
                    progress_callback(i + 1, len(image_paths), image_path)
                
                # Load image
                image_data = ImageProcessor.load_image(image_path)
                if image_data is None:
                    stats['failed_images'] += 1
                    stats['errors'].append(f"Failed to load: {image_path}")
                    continue
                
                image, metadata = image_data
                
                # Validate image quality
                quality = ImageProcessor.validate_image_quality(image)
                if not quality['overall_ok']:
                    logger.warning(f"Poor quality image skipped: {image_path}")
                    stats['failed_images'] += 1
                    continue
                
                # Add image to database
                image_id = catalog_db.add_image(
                    file_path=image_path,
                    file_size=metadata['file_size'],
                    width=metadata['width'],
                    height=metadata['height']
                )
                
                # Process faces
                face_detections, process_metadata = self.face_processor.process_image(image_path)
                
                # Process each detected face
                for j, face_detection in enumerate(face_detections):
                    if face_detection.embedding is None:
                        continue
                    
                    # Generate unique IDs
                    face_id = f"{image_id}_{j}"
                    embedding_id = f"emb_{face_id}"
                    
                    # Generate thumbnails
                    face_thumb_path = thumbnails_path / "faces" / f"{face_id}.webp"
                    context_thumb_path = thumbnails_path / "context" / f"{face_id}.webp"
                    
                    # Create thumbnail directories
                    face_thumb_path.parent.mkdir(parents=True, exist_ok=True)
                    context_thumb_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    # Generate thumbnails
                    face_thumb_success = self.thumbnail_generator.generate_face_thumbnail(
                        image, face_detection, str(face_thumb_path)
                    )
                    
                    context_thumb_success = self.thumbnail_generator.generate_context_thumbnail(
                        image, face_detection, str(context_thumb_path)
                    )
                    
                    # Add embedding to vector database
                    vector_metadata = {
                        'face_id': face_id,
                        'image_path': image_path,
                        'confidence': face_detection.confidence,
                        'quality': face_detection.quality_score
                    }
                    
                    vector_db.add_embedding(
                        embedding_id, 
                        face_detection.embedding, 
                        vector_metadata
                    )
                    
                    # Add face to catalog database
                    catalog_db.add_face(
                        image_id=image_id,
                        face_detection=face_detection,
                        embedding_id=embedding_id,
                        face_thumbnail_path=str(face_thumb_path) if face_thumb_success else None,
                        context_thumbnail_path=str(context_thumb_path) if context_thumb_success else None
                    )
                
                # Update image processing status
                catalog_db.update_image_processed(
                    image_id=image_id,
                    face_count=len(face_detections),
                    processing_time=process_metadata.get('processing_time', 0.0)
                )
                
                stats['processed_images'] += 1
                stats['total_faces'] += len(face_detections)
                
            except Exception as e:
                logger.error(f"Error processing image {image_path}: {e}")
                stats['failed_images'] += 1
                stats['errors'].append(f"Error processing {image_path}: {str(e)}")
        
        stats['processing_time'] = time.time() - start_time
        
        return stats
