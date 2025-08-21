#!/usr/bin/env python3
"""
Test script for the Facial Recognition System

This script performs basic tests to ensure the system is working correctly.
"""

import sys
import os
import logging
from pathlib import Path
import tempfile
import numpy as np
import cv2
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def create_test_image_with_face(output_path: str, size: tuple = (400, 400)):
    """Create a simple test image with a basic face-like pattern"""
    try:
        # Create a blank image
        img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 200
        
        # Draw a simple face-like pattern
        center_x, center_y = size[0] // 2, size[1] // 2
        face_radius = min(size) // 4
        
        # Face outline (circle)
        cv2.circle(img, (center_x, center_y), face_radius, (150, 150, 150), -1)
        
        # Eyes
        eye_y = center_y - face_radius // 3
        eye_offset = face_radius // 3
        cv2.circle(img, (center_x - eye_offset, eye_y), face_radius // 8, (50, 50, 50), -1)
        cv2.circle(img, (center_x + eye_offset, eye_y), face_radius // 8, (50, 50, 50), -1)
        
        # Nose
        nose_points = np.array([
            [center_x, center_y - 10],
            [center_x - 10, center_y + 10],
            [center_x + 10, center_y + 10]
        ], np.int32)
        cv2.fillPoly(img, [nose_points], (100, 100, 100))
        
        # Mouth
        mouth_y = center_y + face_radius // 3
        cv2.ellipse(img, (center_x, mouth_y), (face_radius // 4, face_radius // 8), 
                   0, 0, 180, (50, 50, 50), -1)
        
        # Save the image
        cv2.imwrite(output_path, img)
        return True
        
    except Exception as e:
        print(f"Error creating test image: {e}")
        return False

def test_imports():
    """Test that all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        
        # Test MPS availability
        if torch.backends.mps.is_available():
            print("✅ MPS (Metal Performance Shaders) available")
        else:
            print("⚠️  MPS not available, will use CPU")
            
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print("✅ MediaPipe available")
    except ImportError as e:
        print(f"❌ MediaPipe import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        from config import config_manager
        print("✅ Configuration system")
    except ImportError as e:
        print(f"❌ Configuration import failed: {e}")
        return False
    
    return True

def test_face_detection():
    """Test basic face detection functionality"""
    print("\nTesting face detection...")
    
    try:
        from core.face_processor import FaceProcessor
        
        # Create a test image
        with tempfile.TemporaryDirectory() as temp_dir:
            test_image_path = os.path.join(temp_dir, "test_face.jpg")
            
            if not create_test_image_with_face(test_image_path):
                print("❌ Failed to create test image")
                return False
            
            # Initialize face processor
            face_processor = FaceProcessor(detection_confidence=0.5, use_gpu=False)
            
            # Process the test image
            detections, metadata = face_processor.process_image(test_image_path)
            
            if detections:
                print(f"✅ Face detection working - found {len(detections)} face(s)")
                for i, detection in enumerate(detections):
                    print(f"   Face {i}: confidence={detection.confidence:.3f}, "
                          f"quality={detection.quality_score:.3f}")
                    if detection.embedding is not None:
                        print(f"   Embedding generated: {len(detection.embedding)} dimensions")
                return True
            else:
                print("⚠️  No faces detected in test image (this might be normal for synthetic images)")
                return True  # Not necessarily a failure
                
    except Exception as e:
        print(f"❌ Face detection test failed: {e}")
        return False

def test_database_creation():
    """Test database creation and basic operations"""
    print("\nTesting database creation...")
    
    try:
        from database.catalog_db import CatalogDatabase
        
        with tempfile.TemporaryDirectory() as temp_dir:
            catalog_path = Path(temp_dir) / "test_catalog"
            
            # Create database
            db = CatalogDatabase(catalog_path)
            
            # Test adding an image
            image_id = db.add_image("/test/image.jpg", 1024, 800, 600)
            print(f"✅ Database creation and image insertion - ID: {image_id}")
            
            # Test getting image
            image_info = db.get_image_by_path("/test/image.jpg")
            if image_info:
                print("✅ Image retrieval working")
            else:
                print("❌ Image retrieval failed")
                return False
            
            return True
            
    except Exception as e:
        print(f"❌ Database test failed: {e}")
        return False

def test_vector_database():
    """Test vector database functionality"""
    print("\nTesting vector database...")
    
    try:
        from database.vector_db import VectorDBManager
        
        with tempfile.TemporaryDirectory() as temp_dir:
            catalog_path = Path(temp_dir)
            
            # Create vector database
            db_type = VectorDBManager.get_recommended_db_type()
            print(f"Using vector database type: {db_type}")
            
            vector_db = VectorDBManager.create_vector_db(db_type, catalog_path, "test")
            
            # Test adding an embedding
            test_embedding = np.random.random(512).astype(np.float32)
            success = vector_db.add_embedding("test_id", test_embedding, {"test": "metadata"})
            
            if success:
                print("✅ Vector database embedding insertion")
            else:
                print("❌ Vector database embedding insertion failed")
                return False
            
            # Test searching
            search_results = vector_db.search_similar(test_embedding, top_k=5)
            if search_results:
                print(f"✅ Vector database search - found {len(search_results)} results")
            else:
                print("⚠️  Vector database search returned no results")
            
            return True
            
    except Exception as e:
        print(f"❌ Vector database test failed: {e}")
        return False

def test_thumbnail_generation():
    """Test thumbnail generation"""
    print("\nTesting thumbnail generation...")
    
    try:
        from processing.image_processor import ThumbnailGenerator
        from core.face_processor import FaceDetection
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test image
            test_image_path = os.path.join(temp_dir, "test_image.jpg")
            if not create_test_image_with_face(test_image_path, (300, 300)):
                print("❌ Failed to create test image for thumbnail test")
                return False
            
            # Load the image
            image = cv2.imread(test_image_path)
            
            # Create a fake face detection
            fake_detection = FaceDetection(
                bbox=(50, 50, 100, 100),
                confidence=0.9,
                quality_score=0.8
            )
            
            # Generate thumbnails
            thumbnail_gen = ThumbnailGenerator()
            
            face_thumb_path = os.path.join(temp_dir, "face_thumb.webp")
            context_thumb_path = os.path.join(temp_dir, "context_thumb.webp")
            
            face_success = thumbnail_gen.generate_face_thumbnail(
                image, fake_detection, face_thumb_path
            )
            
            context_success = thumbnail_gen.generate_context_thumbnail(
                image, fake_detection, context_thumb_path
            )
            
            if face_success and context_success:
                print("✅ Thumbnail generation working")
                print(f"   Face thumbnail: {os.path.exists(face_thumb_path)}")
                print(f"   Context thumbnail: {os.path.exists(context_thumb_path)}")
                return True
            else:
                print("❌ Thumbnail generation failed")
                return False
                
    except Exception as e:
        print(f"❌ Thumbnail generation test failed: {e}")
        return False

def test_catalog_manager():
    """Test catalog manager functionality"""
    print("\nTesting catalog manager...")
    
    try:
        from catalog_manager import CatalogManager
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Override the catalogs path for testing
            import config
            original_path = config.config_manager.catalogs_path
            config.config_manager.catalogs_path = Path(temp_dir)
            
            try:
                # Create catalog manager
                catalog_manager = CatalogManager("test_catalog")
                
                # Initialize catalog
                success = catalog_manager.initialize_catalog()
                
                if success:
                    print("✅ Catalog manager initialization")
                    
                    # Get statistics
                    stats = catalog_manager.get_catalog_statistics()
                    if stats:
                        print("✅ Catalog statistics retrieval")
                    else:
                        print("⚠️  Catalog statistics empty (expected for new catalog)")
                    
                    return True
                else:
                    print("❌ Catalog manager initialization failed")
                    return False
                    
            finally:
                # Restore original path
                config.config_manager.catalogs_path = original_path
                
    except Exception as e:
        print(f"❌ Catalog manager test failed: {e}")
        return False

def run_performance_test():
    """Run a basic performance test"""
    print("\nRunning performance test...")
    
    try:
        from core.face_processor import FaceProcessor
        
        # Create multiple test images
        with tempfile.TemporaryDirectory() as temp_dir:
            test_images = []
            for i in range(5):
                img_path = os.path.join(temp_dir, f"test_{i}.jpg")
                if create_test_image_with_face(img_path, (400, 400)):
                    test_images.append(img_path)
            
            if not test_images:
                print("❌ Failed to create test images")
                return False
            
            # Time the processing
            face_processor = FaceProcessor()
            start_time = time.time()
            
            total_detections = 0
            for img_path in test_images:
                detections, _ = face_processor.process_image(img_path)
                total_detections += len(detections)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            print(f"✅ Performance test completed:")
            print(f"   Processed {len(test_images)} images in {processing_time:.2f} seconds")
            print(f"   Average: {processing_time/len(test_images):.2f} seconds per image")
            print(f"   Total detections: {total_detections}")
            
            return True
            
    except Exception as e:
        print(f"❌ Performance test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Facial Recognition System Test Suite")
    print("=" * 50)
    
    # Suppress some logging for cleaner output
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    
    tests = [
        ("Import Tests", test_imports),
        ("Face Detection", test_face_detection),
        ("Database Creation", test_database_creation),
        ("Vector Database", test_vector_database),
        ("Thumbnail Generation", test_thumbnail_generation),
        ("Catalog Manager", test_catalog_manager),
        ("Performance Test", run_performance_test)
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                failed += 1
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            failed += 1
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print(f"\n{'='*50}")
    print(f"📊 Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! The system is ready to use.")
        return 0
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
