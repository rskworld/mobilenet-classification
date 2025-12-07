"""
Inference Script for MobileNet V2 Classification
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script performs real-time image classification using trained MobileNet V2 model.
"""

import argparse
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import os
from data_utils import preprocess_image_tf, decode_predictions_tf
from model_utils import load_model_tf


def predict_image(model, image_path, class_names=None, top=5):
    """
    Predict class for a single image
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Trained Keras model
        image_path: Path to the image file
        class_names: List of class names (optional)
        top: Number of top predictions to return
    
    Returns:
        List of (class_name, probability) tuples
    """
    # Preprocess image
    img_array = preprocess_image_tf(image_path)
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    
    # Decode predictions
    if class_names is None:
        # Try to use ImageNet classes
        try:
            decoded = decode_predictions_tf(predictions, top=top)
            return decoded
        except:
            # Use indices if class names not available
            top_indices = np.argsort(predictions[0])[-top:][::-1]
            results = [(f"Class_{i}", float(predictions[0][i])) for i in top_indices]
            return results
    else:
        # Use provided class names
        top_indices = np.argsort(predictions[0])[-top:][::-1]
        results = [(class_names[i], float(predictions[0][i])) for i in top_indices]
        return results


def predict_webcam(model, class_names=None, camera_index=0):
    """
    Real-time classification using webcam
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Trained Keras model
        class_names: List of class names (optional)
        camera_index: Camera device index
    """
    print("Starting webcam inference...")
    print("Press 'q' to quit")
    
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame for model input
        frame_resized = cv2.resize(frame, (224, 224))
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        img_array = np.expand_dims(frame_rgb, axis=0)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)
        
        # Get top prediction
        top_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][top_idx])
        
        if class_names:
            label = class_names[top_idx]
        else:
            label = f"Class_{top_idx}"
        
        # Display prediction on frame
        text = f"{label}: {confidence:.2f}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   1, (0, 255, 0), 2)
        
        cv2.imshow('MobileNet V2 Classification', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='MobileNet V2 Image Classification Inference')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to the trained model file (uses pre-trained ImageNet if not provided)')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to image file for classification')
    parser.add_argument('--webcam', action='store_true',
                       help='Use webcam for real-time classification')
    parser.add_argument('--top', type=int, default=5,
                       help='Number of top predictions to show (default: 5)')
    parser.add_argument('--class_names', type=str, default=None,
                       help='Path to file containing class names (one per line)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("MobileNet V2 Inference Script")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    # Load model
    if args.model_path and os.path.exists(args.model_path):
        print(f"\nLoading model from {args.model_path}...")
        model = load_model_tf(args.model_path)
    else:
        if args.model_path:
            print(f"\nWarning: Model file '{args.model_path}' not found!")
        print("Using pre-trained ImageNet MobileNet V2...")
        model = tf.keras.applications.MobileNetV2(
            weights='imagenet',
            input_shape=(224, 224, 3)
        )
        print("Pre-trained model loaded successfully!")
    
    # Load class names if provided
    class_names = None
    if args.class_names and os.path.exists(args.class_names):
        with open(args.class_names, 'r') as f:
            class_names = [line.strip() for line in f.readlines()]
        print(f"Loaded {len(class_names)} class names")
    
    # Webcam mode
    if args.webcam:
        predict_webcam(model, class_names)
        return
    
    # Image mode
    if args.image is None:
        print("Error: Please provide --image or --webcam option")
        return
    
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found!")
        return
    
    # Predict
    print(f"\nClassifying image: {args.image}")
    predictions = predict_image(model, args.image, class_names, top=args.top)
    
    print("\nTop Predictions:")
    print("-" * 60)
    for i, (class_name, probability) in enumerate(predictions, 1):
        print(f"{i}. {class_name}: {probability:.4f} ({probability*100:.2f}%)")
    print("-" * 60)


if __name__ == '__main__':
    main()

