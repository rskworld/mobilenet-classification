"""
Visualization Tools for MobileNet V2
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides visualization tools for model analysis and results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import tensorflow as tf
from tensorflow import keras


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training history (accuracy and loss)
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        history: Training history object from model.fit()
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    if 'accuracy' in history.history:
        axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    if 'val_accuracy' in history.history:
        axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    if 'loss' in history.history:
        axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
    if 'val_loss' in history.history:
        axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {save_path}")
    plt.show()


def visualize_predictions(model, image_path, class_names=None, top=5, save_path=None):
    """
    Visualize model predictions on an image
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Trained Keras model
        image_path: Path to image file
        class_names: List of class names (optional)
        top: Number of top predictions to show
        save_path: Path to save visualization (optional)
    """
    from PIL import Image
    from data_utils import preprocess_image_tf
    
    # Load and preprocess image
    img = Image.open(image_path)
    img_array = preprocess_image_tf(image_path)
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    
    # Get top predictions
    if class_names is None:
        try:
            decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=top)[0]
            classes = [name for _, name, _ in decoded]
            scores = [score for _, _, score in decoded]
        except:
            top_indices = np.argsort(predictions[0])[-top:][::-1]
            classes = [f"Class_{i}" for i in top_indices]
            scores = [float(predictions[0][i]) for i in top_indices]
    else:
        top_indices = np.argsort(predictions[0])[-top:][::-1]
        classes = [class_names[i] for i in top_indices]
        scores = [float(predictions[0][i]) for i in top_indices]
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Show image
    axes[0].imshow(img)
    axes[0].axis('off')
    axes[0].set_title('Input Image', fontsize=14, fontweight='bold')
    
    # Show predictions
    axes[1].barh(classes, scores, color='steelblue')
    axes[1].set_xlabel('Confidence Score', fontsize=12)
    axes[1].set_title('Top Predictions', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    # Add confidence percentages
    for i, (class_name, score) in enumerate(zip(classes, scores)):
        axes[1].text(score + 0.01, i, f'{score*100:.2f}%', 
                    va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Prediction visualization saved to: {save_path}")
    
    plt.show()
    
    return classes, scores


def plot_model_comparison(models_info, save_path='model_comparison.png'):
    """
    Compare different model configurations
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        models_info: List of dicts with 'name', 'params', 'size_mb', 'accuracy'
        save_path: Path to save the plot
    """
    names = [m['name'] for m in models_info]
    params = [m['params'] for m in models_info]
    sizes = [m['size_mb'] for m in models_info]
    accuracies = [m.get('accuracy', 0) for m in models_info]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Parameters comparison
    axes[0].bar(names, params, color='skyblue')
    axes[0].set_title('Model Parameters', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Number of Parameters', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Model size comparison
    axes[1].bar(names, sizes, color='lightcoral')
    axes[1].set_title('Model Size', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Size (MB)', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Accuracy comparison (if available)
    if any(accuracies):
        axes[2].bar(names, accuracies, color='lightgreen')
        axes[2].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Accuracy', fontsize=12)
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Model comparison plot saved to: {save_path}")
    plt.show()


def visualize_feature_maps(model, image_path, layer_name=None, save_path=None):
    """
    Visualize feature maps from a specific layer
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras model
        image_path: Path to input image
        layer_name: Name of layer to visualize (if None, uses first conv layer)
        save_path: Path to save visualization
    """
    from data_utils import preprocess_image_tf
    
    # Preprocess image
    img_array = preprocess_image_tf(image_path)
    
    # Get layer
    if layer_name is None:
        # Find first convolutional layer
        for layer in model.layers:
            if 'conv' in layer.name.lower():
                layer_name = layer.name
                break
    
    if layer_name is None:
        print("Could not find a convolutional layer to visualize")
        return
    
    # Create model to get intermediate outputs
    intermediate_model = keras.Model(
        inputs=model.input,
        outputs=model.get_layer(layer_name).output
    )
    
    # Get feature maps
    feature_maps = intermediate_model.predict(img_array, verbose=0)
    
    # Visualize first 16 feature maps
    num_features = min(16, feature_maps.shape[-1])
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    fig.suptitle(f'Feature Maps from Layer: {layer_name}', fontsize=14, fontweight='bold')
    
    for i in range(num_features):
        row, col = i // 4, i % 4
        axes[row, col].imshow(feature_maps[0, :, :, i], cmap='viridis')
        axes[row, col].axis('off')
        axes[row, col].set_title(f'Feature {i+1}', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature maps visualization saved to: {save_path}")
    
    plt.show()

