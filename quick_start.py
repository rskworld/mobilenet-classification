"""
Quick Start Script - Test the Project
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script provides a quick way to test if everything is working.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path


def test_imports():
    """Test if all required packages are imported"""
    print("Testing imports...")
    
    try:
        import tensorflow as tf
        print(f"  ✓ TensorFlow {tf.__version__}")
    except ImportError:
        print("  ✗ TensorFlow not found")
        return False
    
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
    except ImportError:
        print("  ⚠ PyTorch not found (optional)")
    
    try:
        import numpy as np
        print(f"  ✓ NumPy {np.__version__}")
    except ImportError:
        print("  ✗ NumPy not found")
        return False
    
    try:
        from PIL import Image
        print("  ✓ Pillow")
    except ImportError:
        print("  ✗ Pillow not found")
        return False
    
    try:
        import cv2
        print(f"  ✓ OpenCV {cv2.__version__}")
    except ImportError:
        print("  ⚠ OpenCV not found (optional)")
    
    try:
        import matplotlib
        print(f"  ✓ Matplotlib {matplotlib.__version__}")
    except ImportError:
        print("  ⚠ Matplotlib not found (optional)")
    
    return True


def test_model_creation():
    """Test if model can be created"""
    print("\nTesting model creation...")
    
    try:
        from models.mobilenet_v2 import get_mobilenet_v2_tf
        
        model = get_mobilenet_v2_tf(
            input_shape=(224, 224, 3),
            num_classes=10,
            alpha=1.0
        )
        
        params = model.count_params()
        print(f"  ✓ Model created successfully")
        print(f"  ✓ Parameters: {params:,}")
        return True
    except Exception as e:
        print(f"  ✗ Model creation failed: {e}")
        return False


def test_pretrained_model():
    """Test loading pre-trained model"""
    print("\nTesting pre-trained model...")
    
    try:
        model = tf.keras.applications.MobileNetV2(
            weights='imagenet',
            input_shape=(224, 224, 3)
        )
        
        # Test inference
        dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
        dummy_input = tf.keras.applications.mobilenet_v2.preprocess_input(dummy_input)
        
        prediction = model.predict(dummy_input, verbose=0)
        
        print(f"  ✓ Pre-trained model loaded")
        print(f"  ✓ Inference test passed (output shape: {prediction.shape})")
        return True
    except Exception as e:
        print(f"  ✗ Pre-trained model test failed: {e}")
        return False


def test_utilities():
    """Test utility functions"""
    print("\nTesting utility functions...")
    
    try:
        from data_utils import preprocess_image_tf, create_data_generator
        from model_utils import save_model_tf, load_model_tf
        print("  ✓ Data utilities imported")
        print("  ✓ Model utilities imported")
        return True
    except Exception as e:
        print(f"  ✗ Utility import failed: {e}")
        return False


def test_directories():
    """Test if required directories exist"""
    print("\nTesting directory structure...")
    
    required_dirs = ['models']
    all_exist = True
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"  ✓ {dir_name}/ exists")
        else:
            print(f"  ⚠ {dir_name}/ not found (will be created when needed)")
    
    return True


def main():
    """Main test function"""
    print("=" * 60)
    print("MobileNet V2 Project - Quick Start Test")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Model Creation", test_model_creation()))
    results.append(("Pre-trained Model", test_pretrained_model()))
    results.append(("Utilities", test_utilities()))
    results.append(("Directories", test_directories()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:<20} {status}")
    
    all_passed = all(result[1] for result in results)
    
    print("=" * 60)
    
    if all_passed:
        print("\n✓ All tests passed! Project is ready to use.")
        print("\nNext steps:")
        print("  1. Run demo: python demo.py")
        print("  2. Create sample data: python create_sample_data.py")
        print("  3. Train model: python train.py --data_dir sample_data")
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")
        print("Try running: pip install -r requirements.txt")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

