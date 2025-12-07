"""
Model Utilities for MobileNet V2
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides utility functions for model management, saving, loading,
and evaluation.
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import torch


def save_model_tf(model, filepath, include_optimizer=True):
    """
    Save TensorFlow/Keras model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras model to save
        filepath: Path to save the model
        include_optimizer: Whether to save optimizer state
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    model.save(filepath, include_optimizer=include_optimizer)
    print(f"Model saved to {filepath}")


def load_model_tf(filepath):
    """
    Load TensorFlow/Keras model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        filepath: Path to the saved model
    
    Returns:
        Loaded Keras model
    """
    model = keras.models.load_model(filepath)
    print(f"Model loaded from {filepath}")
    return model


def save_model_torch(model, filepath, optimizer=None, epoch=None, loss=None):
    """
    Save PyTorch model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: PyTorch model to save
        filepath: Path to save the model
        optimizer: Optimizer state (optional)
        epoch: Current epoch (optional)
        loss: Current loss (optional)
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'num_classes': model.num_classes,
        'width_mult': model.width_mult
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if loss is not None:
        checkpoint['loss'] = loss
    
    torch.save(checkpoint, filepath)
    print(f"Model saved to {filepath}")


def load_model_torch(filepath, model_class=None):
    """
    Load PyTorch model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        filepath: Path to the saved model
        model_class: Model class to instantiate (optional)
    
    Returns:
        Loaded PyTorch model
    """
    checkpoint = torch.load(filepath, map_location='cpu')
    
    if model_class is None:
        from models.mobilenet_v2 import MobileNetV2_PyTorch
        model_class = MobileNetV2_PyTorch
    
    model = model_class(
        num_classes=checkpoint.get('num_classes', 1000),
        width_mult=checkpoint.get('width_mult', 1.0)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded from {filepath}")
    return model


def evaluate_model_tf(model, test_generator):
    """
    Evaluate TensorFlow model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras model
        test_generator: Test data generator
    
    Returns:
        Dictionary with evaluation metrics
    """
    results = model.evaluate(test_generator, verbose=1)
    
    if isinstance(results, list):
        metrics = {
            'loss': results[0],
            'accuracy': results[1] if len(results) > 1 else None
        }
    else:
        metrics = {'loss': results}
    
    return metrics


def get_model_summary(model):
    """
    Get model summary
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras or PyTorch model
    
    Returns:
        Model summary string
    """
    if isinstance(model, keras.Model):
        model.summary()
    elif isinstance(model, torch.nn.Module):
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
    else:
        print("Model type not recognized")


def convert_to_tflite(model, output_path, quantize=False):
    """
    Convert TensorFlow model to TensorFlow Lite for mobile deployment
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras model
        output_path: Path to save the TFLite model
        quantize: Whether to apply quantization
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"TFLite model saved to {output_path}")

