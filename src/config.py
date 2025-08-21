"""
Facial Recognition System - Core Configuration Module

This module manages system-wide configuration, database connections,
and provides utilities for the facial recognition system.

Author: Your Name
Created: 2025-08-21
License: MIT
"""

import os
import json
import sqlite3
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('face_recognition.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

@dataclass
class CatalogConfig:
    """Configuration for a single catalog"""
    name: str
    disc_path: str
    catalog_path: str
    created_date: str
    last_updated: str
    total_images: int = 0
    total_faces: int = 0
    status: str = "unprocessed"  # unprocessed, processing, completed, error
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CatalogConfig':
        return cls(**data)

@dataclass
class SystemConfig:
    """System-wide configuration"""
    # Processing settings
    batch_size: int = 50
    max_workers: int = 4
    face_detection_confidence: float = 0.7
    face_similarity_threshold: float = 0.85
    
    # Storage settings
    thumbnail_size: int = 128
    context_thumbnail_size: int = 256
    image_formats: List[str] = None
    
    # Performance settings
    use_gpu: bool = True
    memory_limit_gb: float = 4.0
    checkpoint_interval: int = 100
    
    # Database settings
    vector_db_host: str = "localhost"
    vector_db_port: int = 6333
    
    def __post_init__(self):
        if self.image_formats is None:
            self.image_formats = ['.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.webp']

class ConfigManager:
    """Manages system and catalog configurations"""
    
    def __init__(self, base_path: str = None):
        if base_path is None:
            base_path = Path(__file__).parent.parent
        
        self.base_path = Path(base_path)
        self.catalogs_path = self.base_path / "catalogs"
        self.config_file = self.base_path / "config.yaml"
        self.master_db_path = self.base_path / "master_index.db"
        
        # Ensure directories exist
        self.catalogs_path.mkdir(exist_ok=True)
        
        # Load or create system config
        self.system_config = self._load_system_config()
        
        # Initialize master database
        self._init_master_database()
    
    def _load_system_config(self) -> SystemConfig:
        """Load system configuration from file"""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    config_data = yaml.safe_load(f)
                    return SystemConfig(**config_data)
            else:
                # Create default config
                config = SystemConfig()
                self.save_system_config(config)
                return config
        except Exception as e:
            logger.warning(f"Error loading config, using defaults: {e}")
            return SystemConfig()
    
    def save_system_config(self, config: SystemConfig = None):
        """Save system configuration to file"""
        if config is None:
            config = self.system_config
            
        try:
            with open(self.config_file, 'w') as f:
                yaml.dump(asdict(config), f, default_flow_style=False)
            logger.info(f"System config saved to {self.config_file}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")
    
    def _init_master_database(self):
        """Initialize the master index database"""
        try:
            with sqlite3.connect(self.master_db_path) as conn:
                cursor = conn.cursor()
                
                # Catalogs table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS catalogs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT UNIQUE NOT NULL,
                        disc_path TEXT NOT NULL,
                        catalog_path TEXT NOT NULL,
                        created_date TEXT NOT NULL,
                        last_updated TEXT NOT NULL,
                        total_images INTEGER DEFAULT 0,
                        total_faces INTEGER DEFAULT 0,
                        status TEXT DEFAULT 'unprocessed'
                    )
                """)
                
                # Global face index for cross-catalog search
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS global_face_index (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        face_id TEXT NOT NULL,
                        catalog_name TEXT NOT NULL,
                        image_path TEXT NOT NULL,
                        embedding_id TEXT NOT NULL,
                        confidence_score REAL,
                        created_date TEXT NOT NULL,
                        FOREIGN KEY (catalog_name) REFERENCES catalogs (name)
                    )
                """)
                
                # Processing sessions for recovery
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS processing_sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        catalog_name TEXT NOT NULL,
                        session_id TEXT UNIQUE NOT NULL,
                        start_time TEXT NOT NULL,
                        end_time TEXT,
                        total_images INTEGER,
                        processed_images INTEGER DEFAULT 0,
                        failed_images INTEGER DEFAULT 0,
                        status TEXT DEFAULT 'active',
                        last_checkpoint TEXT
                    )
                """)
                
                conn.commit()
                logger.info("Master database initialized successfully")
                
        except Exception as e:
            logger.error(f"Error initializing master database: {e}")
            raise
    
    def register_catalog(self, catalog_config: CatalogConfig) -> bool:
        """Register a new catalog in the master index"""
        try:
            with sqlite3.connect(self.master_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO catalogs 
                    (name, disc_path, catalog_path, created_date, last_updated, 
                     total_images, total_faces, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    catalog_config.name,
                    catalog_config.disc_path,
                    catalog_config.catalog_path,
                    catalog_config.created_date,
                    catalog_config.last_updated,
                    catalog_config.total_images,
                    catalog_config.total_faces,
                    catalog_config.status
                ))
                conn.commit()
                logger.info(f"Catalog '{catalog_config.name}' registered successfully")
                return True
                
        except Exception as e:
            logger.error(f"Error registering catalog: {e}")
            return False
    
    def get_catalog_config(self, catalog_name: str) -> Optional[CatalogConfig]:
        """Get configuration for a specific catalog"""
        try:
            with sqlite3.connect(self.master_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT name, disc_path, catalog_path, created_date, last_updated,
                           total_images, total_faces, status
                    FROM catalogs WHERE name = ?
                """, (catalog_name,))
                
                row = cursor.fetchone()
                if row:
                    return CatalogConfig(*row)
                return None
                
        except Exception as e:
            logger.error(f"Error getting catalog config: {e}")
            return None
    
    def list_catalogs(self) -> List[CatalogConfig]:
        """List all registered catalogs"""
        try:
            with sqlite3.connect(self.master_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT name, disc_path, catalog_path, created_date, last_updated,
                           total_images, total_faces, status
                    FROM catalogs ORDER BY last_updated DESC
                """)
                
                return [CatalogConfig(*row) for row in cursor.fetchall()]
                
        except Exception as e:
            logger.error(f"Error listing catalogs: {e}")
            return []
    
    def update_catalog_stats(self, catalog_name: str, total_images: int = None, 
                           total_faces: int = None, status: str = None):
        """Update catalog statistics"""
        try:
            updates = []
            values = []
            
            if total_images is not None:
                updates.append("total_images = ?")
                values.append(total_images)
            
            if total_faces is not None:
                updates.append("total_faces = ?")
                values.append(total_faces)
            
            if status is not None:
                updates.append("status = ?")
                values.append(status)
            
            updates.append("last_updated = datetime('now')")
            values.append(catalog_name)
            
            if updates:
                with sqlite3.connect(self.master_db_path) as conn:
                    cursor = conn.cursor()
                    query = f"UPDATE catalogs SET {', '.join(updates)} WHERE name = ?"
                    cursor.execute(query, values)
                    conn.commit()
                    
        except Exception as e:
            logger.error(f"Error updating catalog stats: {e}")
    
    def get_catalog_path(self, catalog_name: str) -> Path:
        """Get the full path for a catalog directory"""
        return self.catalogs_path / catalog_name
    
    def create_catalog_structure(self, catalog_name: str) -> Path:
        """Create the directory structure for a new catalog"""
        catalog_path = self.get_catalog_path(catalog_name)
        
        # Create directories
        catalog_path.mkdir(exist_ok=True)
        (catalog_path / "thumbnails").mkdir(exist_ok=True)
        (catalog_path / "thumbnails" / "faces").mkdir(exist_ok=True)
        (catalog_path / "thumbnails" / "context").mkdir(exist_ok=True)
        
        return catalog_path

# Global configuration instance
config_manager = ConfigManager()
