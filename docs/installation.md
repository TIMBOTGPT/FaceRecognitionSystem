# Installation Guide

This guide will help you install and set up the Facial Recognition System on your macOS M1 device.

## System Requirements

- **macOS 11.0+** (Big Sur or later)
- **Apple Silicon** (M1/M2/M3) recommended for optimal performance
- **8GB+ RAM** (16GB recommended for large catalogs)
- **50GB+ free disk space** for catalogs and thumbnails
- **Python 3.8+**

## Quick Installation

1. **Clone or download the repository:**
   ```bash
   git clone <repository-url>
   cd FaceRecognitionSystem
   ```

2. **Run the setup script:**
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```

The setup script will automatically:
- Check system requirements
- Install Homebrew if needed
- Install system dependencies (cmake, opencv, etc.)
- Create a Python virtual environment
- Install all required Python packages
- Set up the project structure
- Create convenience scripts

## Manual Installation

If you prefer to install manually:

### 1. Install System Dependencies

```bash
# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install system packages
brew install cmake pkg-config opencv
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Test Installation

```bash
python3 src/main.py version
```

## Troubleshooting

### Common Issues

**1. Python version too old:**
```bash
# Install newer Python via Homebrew
brew install python@3.11
# Update your PATH or use python3.11 directly
```

**2. OpenCV installation fails:**
```bash
# Install OpenCV via Homebrew first
brew install opencv
# Then retry pip install
```

**3. InsightFace installation issues:**
```bash
# If InsightFace fails, the system will use fallback methods
# This is not critical for basic functionality
```

**4. Memory issues during setup:**
```bash
# Close other applications to free up memory
# Or install packages one by one:
pip install torch torchvision
pip install opencv-python
pip install mediapipe
# ... continue with other packages
```

### Verification Steps

1. **Check Python version:**
   ```bash
   python3 --version  # Should be 3.8+
   ```

2. **Test M1 optimization:**
   ```bash
   python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
   ```

3. **Test core libraries:**
   ```bash
   python3 -c "import cv2, mediapipe, numpy; print('Core libraries OK')"
   ```

4. **Test main script:**
   ```bash
   ./face_recognition --help
   ```

## Optional Components

### Vector Database Options

**Qdrant (Recommended):**
- Better performance for large datasets
- Requires running Qdrant server
- Install with Docker: `docker run -p 6333:6333 qdrant/qdrant`

**FAISS (Default):**
- No external dependencies
- Suitable for most use cases
- Automatically used if Qdrant unavailable

### GPU Acceleration

The system automatically detects and uses:
- **Metal Performance Shaders (MPS)** for M1 GPU acceleration
- **Neural Engine** for compatible operations
- **CPU fallback** if GPU unavailable

## Post-Installation Setup

1. **Create your first catalog:**
   ```bash
   ./face_recognition process --disc-path "/path/to/images" --catalog-name "test_catalog"
   ```

2. **Verify processing works:**
   ```bash
   ./face_recognition list-catalogs
   ./face_recognition stats --catalog-name "test_catalog"
   ```

3. **Test similarity search:**
   ```bash
   ./face_recognition search --query-image "/path/to/face.jpg" --catalog-name "test_catalog"
   ```

## Performance Tuning

### For Large Datasets (100K+ images):

1. **Increase batch size:**
   ```bash
   ./face_recognition process --batch-size 100 --disc-path "/path" --catalog-name "large_catalog"
   ```

2. **Monitor memory usage:**
   ```bash
   # Check available memory before processing
   vm_stat
   # Adjust batch size if needed
   ```

3. **Use SSD storage:**
   - Store catalogs on fast SSD storage
   - Keep original images on faster storage during processing

### For Maximum Performance:

1. **Close unnecessary applications**
2. **Use dedicated processing time**
3. **Ensure adequate cooling** (M1 throttles when hot)
4. **Monitor system resources** with Activity Monitor

## Next Steps

Once installation is complete, proceed to the [User Manual](user_manual.md) for detailed usage instructions.
