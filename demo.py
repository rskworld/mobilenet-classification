"""
Demo Script for MobileNet V2 Classification
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script provides a quick demo of MobileNet V2 classification using pre-trained weights.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt


def demo_pretrained_classification():
    """
    Demo using pre-trained MobileNet V2 for ImageNet classification
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("=" * 60)
    print("MobileNet V2 Classification Demo")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    # Load pre-trained MobileNet V2
    print("\nLoading pre-trained MobileNet V2 model...")
    model = tf.keras.applications.MobileNetV2(
        weights='imagenet',
        input_shape=(224, 224, 3)
    )
    print("Model loaded successfully!")
    
    # Display model info
    print(f"\nModel Parameters: {model.count_params():,}")
    print(f"Model Size: ~{model.count_params() * 4 / 1024 / 1024:.2f} MB")
    
    # Create a sample image (random for demo)
    print("\nCreating sample image for classification...")
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Preprocess image
    img_array = np.expand_dims(sample_image, axis=0)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # Make prediction
    print("Making prediction...")
    predictions = model.predict(img_array, verbose=0)
    
    # Decode predictions
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=5)[0]
    
    print("\nTop 5 Predictions:")
    print("-" * 60)
    for i, (class_id, class_name, score) in enumerate(decoded, 1):
        print(f"{i}. {class_name}: {score:.4f} ({score*100:.2f}%)")
    print("-" * 60)
    
    # Visualize
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(sample_image)
    plt.title('Sample Image')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    classes = [name for _, name, _ in decoded]
    scores = [score for _, _, score in decoded]
    plt.barh(classes, scores)
    plt.xlabel('Confidence Score')
    plt.title('Top 5 Predictions')
    plt.tight_layout()
    
    # Save figure
    output_path = 'demo_prediction.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nDemo visualization saved to: {output_path}")
    plt.show()
    
    print("\nDemo completed successfully!")
    print("\nTo use with your own images:")
    print("  python inference.py --model_path models/mobilenet_v2_trained.h5 --image your_image.jpg")


def demo_model_architecture():
    """
    Demo showing MobileNet V2 architecture details
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\n" + "=" * 60)
    print("MobileNet V2 Architecture Demo")
    print("=" * 60)
    
    from models.mobilenet_v2 import get_mobilenet_v2_tf
    
    # Test different width multipliers
    alphas = [0.35, 0.5, 0.75, 1.0]
    
    print("\nWidth Multiplier Comparison:")
    print("-" * 60)
    print(f"{'Alpha':<10} {'Parameters':<15} {'Size (MB)':<15}")
    print("-" * 60)
    
    for alpha in alphas:
        model = get_mobilenet_v2_tf(
            input_shape=(224, 224, 3),
            num_classes=1000,
            alpha=alpha
        )
        params = model.count_params()
        size_mb = params * 4 / 1024 / 1024
        print(f"{alpha:<10.2f} {params:<15,} {size_mb:<15.2f}")
    
    print("-" * 60)
    print("\nLower alpha = smaller, faster, less accurate")
    print("Higher alpha = larger, slower, more accurate")


def main():
    """Main demo function"""
    try:
        # Check TensorFlow version
        print(f"TensorFlow version: {tf.__version__}")
        print(f"Python version: {sys.version}\n")
        
        # Run demos
        demo_pretrained_classification()
        demo_model_architecture()
        
    except Exception as e:
        print(f"\nError during demo: {e}")
        print("\nMake sure you have installed all requirements:")
        print("  pip install -r requirements.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()

