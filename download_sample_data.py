"""
Sample Data Download Script
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script downloads sample images for testing MobileNet V2 classification.
"""

import os
import urllib.request
import zipfile
from pathlib import Path


def download_file(url, destination):
    """
    Download a file from URL
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, destination)
    print(f"Downloaded to {destination}")


def create_sample_dataset():
    """
    Create sample dataset structure with test images
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    # Create directory structure
    base_dir = Path("sample_data")
    train_dir = base_dir / "train"
    test_dir = base_dir / "test"
    
    # Create class directories
    classes = ["cat", "dog", "bird", "car", "airplane"]
    
    for class_name in classes:
        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (test_dir / class_name).mkdir(parents=True, exist_ok=True)
    
    print(f"Created directory structure in {base_dir}")
    return base_dir, classes


def download_sample_images():
    """
    Download sample images from public sources
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("=" * 60)
    print("Sample Data Download Script")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    # Create sample dataset structure
    base_dir, classes = create_sample_dataset()
    
    # Sample image URLs (using placeholder images from Unsplash)
    sample_images = {
        "cat": [
            "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=224&h=224&fit=crop",
            "https://images.unsplash.com/photo-1513245543132-31f507417b26?w=224&h=224&fit=crop",
        ],
        "dog": [
            "https://images.unsplash.com/photo-1517849845537-4d257902454a?w=224&h=224&fit=crop",
            "https://images.unsplash.com/photo-1552053831-71594a27632d?w=224&h=224&fit=crop",
        ],
        "bird": [
            "https://images.unsplash.com/photo-1444464666168-49d633b86797?w=224&h=224&fit=crop",
            "https://images.unsplash.com/photo-1509316785289-025f5b846b35?w=224&h=224&fit=crop",
        ],
        "car": [
            "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?w=224&h=224&fit=crop",
            "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=224&h=224&fit=crop",
        ],
        "airplane": [
            "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=224&h=224&fit=crop",
            "https://images.unsplash.com/photo-1523961131990-5ea7c8b4f273?w=224&h=224&fit=crop",
        ],
    }
    
    print("\nDownloading sample images...")
    downloaded = 0
    
    for class_name, urls in sample_images.items():
        train_class_dir = base_dir / "train" / class_name
        test_class_dir = base_dir / "test" / class_name
        
        for i, url in enumerate(urls):
            try:
                if i < len(urls) - 1:
                    # Most images go to train
                    dest = train_class_dir / f"{class_name}_{i+1}.jpg"
                else:
                    # Last image goes to test
                    dest = test_class_dir / f"{class_name}_test.jpg"
                
                download_file(url, str(dest))
                downloaded += 1
            except Exception as e:
                print(f"Warning: Could not download {url}: {e}")
                # Create placeholder file
                dest.touch()
    
    print(f"\nDownloaded {downloaded} sample images")
    print(f"Sample dataset created at: {base_dir}")
    print("\nNote: For a complete dataset, please download from:")
    print("- ImageNet: https://www.image-net.org/")
    print("- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html")
    print("- Or use your own dataset organized in class folders")


if __name__ == "__main__":
    download_sample_images()

