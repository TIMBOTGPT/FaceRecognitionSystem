# Facial Recognition System for macOS M1

A high-performance facial recognition system designed specifically for macOS M1 hardware, capable of processing large image catalogs with efficient face detection, encoding, and similarity matching across multiple disc images.

## Features

- **M1 Optimized**: Leverages Metal Performance Shaders and Neural Engine
- **Multi-Catalog Support**: Separate catalogs for each disc image
- **Crash-Safe Processing**: Resume from interruptions with data protection
- **Real-Time Progress**: Live progress tracking with ETA calculations
- **Visual Thumbnails**: Face crops and context previews
- **Advanced Search**: Cross-catalog similarity matching with ranking
- **Scalable Architecture**: Handles 100,000+ images efficiently

## Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/FaceRecognitionSystem.git
   cd FaceRecognitionSystem
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Basic Usage

1. **Process a disc image:**
   ```bash
   python src/main.py process --disc-path "/path/to/your/disc.dmg" --catalog-name "vacation_2019"
   ```

2. **Search for similar faces:**
   ```bash
   python src/main.py search --query-image "/path/to/face.jpg" --top-k 20
   ```

3. **Compare across catalogs:**
   ```bash
   python src/main.py compare --catalog1 "vacation_2019" --catalog2 "family_photos"
   ```

## Project Structure

```
FaceRecognitionSystem/
├── src/                    # Source code
│   ├── main.py            # CLI entry point
│   ├── core/              # Core functionality
│   ├── database/          # Database management
│   ├── processing/        # Image processing pipeline
│   └── ui/                # User interface components
├── catalogs/              # Generated face catalogs
├── docs/                  # Documentation
├── tests/                 # Unit tests
├── scripts/               # Utility scripts
└── requirements.txt       # Python dependencies
```

## Performance

- **Processing Speed**: ~50-100 images/minute on M1 Pro
- **Memory Usage**: ~2-4GB for typical operations
- **Storage**: ~10-50KB per face (embeddings + thumbnails)
- **Search Speed**: Sub-second similarity queries

## Architecture

The system uses a multi-catalog architecture where each disc image gets its own isolated database, enabling efficient processing and querying while maintaining data integrity.

### Key Components

- **Face Detection**: MediaPipe + InsightFace for accuracy
- **Embeddings**: 512-dimensional face vectors using ArcFace
- **Storage**: SQLite + Qdrant vector database
- **Thumbnails**: WebP compressed face crops and context images

## Documentation

- [Installation Guide](docs/installation.md)
- [User Manual](docs/user_manual.md)
- [API Documentation](docs/api.md)
- [Development Guide](docs/development.md)

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## System Requirements

- macOS 11.0+ (Big Sur or later)
- Apple Silicon (M1/M2/M3) recommended
- 8GB+ RAM (16GB recommended for large catalogs)
- 50GB+ free disk space for catalogs and thumbnails

## Support

For issues, feature requests, or questions:
- Open an issue on GitHub
- Check the [FAQ](docs/faq.md)
- Review the [troubleshooting guide](docs/troubleshooting.md)
