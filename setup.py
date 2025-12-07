"""
Setup Script for MobileNet V2 Project
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script sets up the project environment and downloads necessary data.
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version():
    """
    Check if Python version is compatible
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✓ Python version: {sys.version.split()[0]}")
    return True


def install_requirements():
    """
    Install required packages
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("✗ Failed to install requirements")
        return False


def create_directories():
    """
    Create necessary directories
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    directories = [
        "models",
        "sample_data/train",
        "sample_data/test",
        "outputs",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")


def download_sample_data():
    """
    Download sample data if requested
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    response = input("\nDownload sample data? (y/n): ").lower().strip()
    if response == 'y':
        try:
            from download_sample_data import download_sample_images
            download_sample_images()
            print("✓ Sample data downloaded")
        except Exception as e:
            print(f"✗ Failed to download sample data: {e}")
    else:
        print("Skipping sample data download")


def verify_installation():
    """
    Verify that key packages are installed
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\nVerifying installation...")
    
    packages = {
        'tensorflow': 'TensorFlow',
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
        'matplotlib': 'Matplotlib'
    }
    
    all_ok = True
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"✓ {name} installed")
        except ImportError:
            print(f"✗ {name} not found")
            all_ok = False
    
    return all_ok


def main():
    """Main setup function"""
    print("=" * 60)
    print("MobileNet V2 Project Setup")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    print("\nCreating directories...")
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("\nWarning: Some packages may not be installed correctly")
        print("Please install manually: pip install -r requirements.txt")
    
    # Verify installation
    if verify_installation():
        print("\n✓ Installation verified successfully")
    else:
        print("\n⚠ Some packages may be missing")
    
    # Download sample data
    download_sample_data()
    
    print("\n" + "=" * 60)
    print("Setup completed!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run demo: python demo.py")
    print("2. Train model: python train.py --data_dir your_data_dir")
    print("3. Run inference: python inference.py --model_path models/model.h5 --image image.jpg")
    print("4. Open notebook: jupyter notebook mobilenet_v2_classification.ipynb")


if __name__ == "__main__":
    main()

