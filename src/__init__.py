"""
Facial Recognition System

A high-performance facial recognition system designed specifically for macOS M1 hardware,
capable of processing large image catalogs with efficient face detection, encoding, 
and similarity matching across multiple disc images.
"""

__version__ = "1.0.0"
__author__ = "Face Recognition Team"
__license__ = "MIT"

from .config import config_manager
from .catalog_manager import CatalogManager

__all__ = ['config_manager', 'CatalogManager']
