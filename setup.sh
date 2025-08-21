#!/usr/bin/env bash
# Setup script for Facial Recognition System on macOS M1

set -e  # Exit on any error

echo "🚀 Setting up Facial Recognition System for macOS M1..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Check if we're on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    print_error "This setup script is designed for macOS only"
    exit 1
fi

# Check for Apple Silicon
if [[ $(uname -m) != "arm64" ]]; then
    print_warning "This system appears to be optimized for Apple Silicon (M1/M2/M3)"
    print_warning "Continuing with setup, but performance may not be optimal"
fi

# Check for Python 3.8+
print_status "Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
    print_success "Found Python $PYTHON_VERSION"
    
    # Check if version is 3.8 or higher
    if python3 -c 'import sys; exit(0 if sys.version_info >= (3, 8) else 1)'; then
        print_success "Python version is compatible"
    else
        print_error "Python 3.8 or higher required, found $PYTHON_VERSION"
        exit 1
    fi
else
    print_error "Python 3 not found. Please install Python 3.8 or higher"
    print_status "You can install Python using Homebrew: brew install python@3.11"
    exit 1
fi

# Check for Homebrew
print_status "Checking for Homebrew..."
if command -v brew &> /dev/null; then
    print_success "Homebrew found"
else
    print_warning "Homebrew not found. Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    print_success "Homebrew installed"
fi

# Install system dependencies
print_status "Installing system dependencies..."

# Install cmake and other build tools needed for some Python packages
brew_packages=("cmake" "pkg-config" "opencv")

for package in "${brew_packages[@]}"; do
    if brew list "$package" &> /dev/null; then
        print_success "$package already installed"
    else
        print_status "Installing $package..."
        brew install "$package"
        print_success "$package installed"
    fi
done

# Create virtual environment
print_status "Creating Python virtual environment..."
if [[ ! -d "venv" ]]; then
    python3 -m venv venv
    print_success "Virtual environment created"
else
    print_success "Virtual environment already exists"
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip

# Install Python dependencies
print_status "Installing Python dependencies..."
pip install -r requirements.txt

print_success "Python dependencies installed"

# Create necessary directories
print_status "Creating directory structure..."
mkdir -p logs
mkdir -p catalogs
mkdir -p temp

print_success "Directory structure created"

# Test basic imports
print_status "Testing basic imports..."
python3 -c "
import torch
import cv2
import numpy as np
import mediapipe as mp
print('✅ Core libraries imported successfully')

# Test MPS availability on M1
if torch.backends.mps.is_available():
    print('✅ MPS (Metal Performance Shaders) available')
else:
    print('⚠️  MPS not available, will use CPU')

# Test MediaPipe
mp_face_detection = mp.solutions.face_detection
print('✅ MediaPipe face detection available')
"

# Make main script executable
print_status "Making main script executable..."
chmod +x src/main.py

# Create convenience symlink
print_status "Creating convenience script..."
cat > face_recognition << 'EOF'
#!/usr/bin/env bash
# Convenience script to run face recognition system

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"

# Activate virtual environment
source venv/bin/activate

# Run the main script with all arguments
python3 src/main.py "$@"
EOF

chmod +x face_recognition

print_success "Convenience script created at ./face_recognition"

# Test installation
print_status "Testing installation..."
./face_recognition version

print_success "🎉 Facial Recognition System setup completed successfully!"

echo ""
echo "📋 Next Steps:"
echo "1. To process a directory of images:"
echo "   ./face_recognition process --disc-path \"/path/to/images\" --catalog-name \"my_catalog\""
echo ""
echo "2. To search for similar faces:"
echo "   ./face_recognition search --query-image \"/path/to/face.jpg\" --catalog-name \"my_catalog\""
echo ""
echo "3. To list all catalogs:"
echo "   ./face_recognition list-catalogs"
echo ""
echo "4. To view help:"
echo "   ./face_recognition --help"
echo ""
echo "📚 Documentation: Check the docs/ directory for detailed usage instructions"
echo ""
print_success "Happy face hunting! 🔍👤"
