"""
Create Sample Dataset for Testing
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script creates a sample dataset using CIFAR-10 or generates synthetic data.
"""

import os
import numpy as np
from PIL import Image
from pathlib import Path
import shutil


def create_synthetic_dataset(num_classes=5, samples_per_class=20, output_dir='sample_data'):
    """
    Create synthetic dataset for testing
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        num_classes: Number of classes
        samples_per_class: Number of samples per class
        output_dir: Output directory
    """
    print("=" * 60)
    print("Creating Sample Dataset")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    # Create directory structure
    base_dir = Path(output_dir)
    train_dir = base_dir / "train"
    test_dir = base_dir / "test"
    
    # Create class directories
    classes = [f"class_{i}" for i in range(num_classes)]
    
    for class_name in classes:
        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (test_dir / class_name).mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating {num_classes} classes with {samples_per_class} samples each...")
    
    # Generate synthetic images
    for class_idx, class_name in enumerate(classes):
        print(f"\nGenerating images for {class_name}...")
        
        # Create images with different colors/patterns for each class
        for i in range(samples_per_class):
            # Create a 224x224 RGB image with class-specific color
            hue = (class_idx * 50) % 255
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # Add class-specific color tint
            img_array[:, :, class_idx % 3] = np.clip(
                img_array[:, :, class_idx % 3] + hue, 0, 255
            )
            
            # Convert to PIL Image
            img = Image.fromarray(img_array)
            
            # Save to train (80%) or test (20%)
            if i < int(samples_per_class * 0.8):
                img_path = train_dir / class_name / f"{class_name}_{i+1}.jpg"
            else:
                img_path = test_dir / class_name / f"{class_name}_test_{i+1}.jpg"
            
            img.save(img_path, 'JPEG')
        
        print(f"  ✓ Created {samples_per_class} images for {class_name}")
    
    print(f"\n✓ Sample dataset created at: {base_dir}")
    print(f"  Training samples: {num_classes * int(samples_per_class * 0.8)}")
    print(f"  Test samples: {num_classes * int(samples_per_class * 0.2)}")
    
    return base_dir, classes


def create_cifar10_sample(output_dir='sample_data'):
    """
    Create sample dataset using CIFAR-10 (if available)
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    try:
        from tensorflow import keras
        from tensorflow.keras.datasets import cifar10
        
        print("Loading CIFAR-10 dataset...")
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        
        # CIFAR-10 class names
        class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        # Create directory structure
        base_dir = Path(output_dir)
        train_dir = base_dir / "train"
        test_dir = base_dir / "test"
        
        for class_name in class_names:
            (train_dir / class_name).mkdir(parents=True, exist_ok=True)
            (test_dir / class_name).mkdir(parents=True, exist_ok=True)
        
        # Save training images (sample 50 per class)
        print("\nSaving training images...")
        for class_idx in range(len(class_names)):
            class_mask = (y_train.flatten() == class_idx)
            class_images = x_train[class_mask][:50]  # Take first 50
            
            for i, img in enumerate(class_images):
                img_pil = Image.fromarray(img)
                img_pil = img_pil.resize((224, 224))  # Resize to MobileNet input size
                img_path = train_dir / class_names[class_idx] / f"{class_names[class_idx]}_{i+1}.jpg"
                img_pil.save(img_path, 'JPEG')
            
            print(f"  ✓ Saved 50 training images for {class_names[class_idx]}")
        
        # Save test images (sample 10 per class)
        print("\nSaving test images...")
        for class_idx in range(len(class_names)):
            class_mask = (y_test.flatten() == class_idx)
            class_images = x_test[class_mask][:10]  # Take first 10
            
            for i, img in enumerate(class_images):
                img_pil = Image.fromarray(img)
                img_pil = img_pil.resize((224, 224))  # Resize to MobileNet input size
                img_path = test_dir / class_names[class_idx] / f"{class_names[class_idx]}_test_{i+1}.jpg"
                img_pil.save(img_path, 'JPEG')
            
            print(f"  ✓ Saved 10 test images for {class_names[class_idx]}")
        
        print(f"\n✓ CIFAR-10 sample dataset created at: {base_dir}")
        return base_dir, class_names
        
    except ImportError:
        print("TensorFlow not available, using synthetic data instead...")
        return create_synthetic_dataset()


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Create sample dataset for testing')
    parser.add_argument('--method', type=str, default='synthetic',
                       choices=['synthetic', 'cifar10'],
                       help='Method to create sample data')
    parser.add_argument('--num_classes', type=int, default=5,
                       help='Number of classes (for synthetic)')
    parser.add_argument('--samples_per_class', type=int, default=20,
                       help='Samples per class (for synthetic)')
    parser.add_argument('--output_dir', type=str, default='sample_data',
                       help='Output directory')
    
    args = parser.parse_args()
    
    if args.method == 'cifar10':
        create_cifar10_sample(args.output_dir)
    else:
        create_synthetic_dataset(
            num_classes=args.num_classes,
            samples_per_class=args.samples_per_class,
            output_dir=args.output_dir
        )
    
    print("\n" + "=" * 60)
    print("Sample dataset ready!")
    print("You can now train the model with:")
    print(f"  python train.py --data_dir {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

