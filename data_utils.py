"""
Data Utilities for MobileNet V2 Classification
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides utilities for data loading, preprocessing, and augmentation
for MobileNet V2 image classification.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
from PIL import Image
import os


def preprocess_image_tf(image_path, target_size=(224, 224)):
    """
    Preprocess image for TensorFlow/Keras MobileNet V2
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        image_path: Path to the image file
        target_size: Target image size (height, width)
    
    Returns:
        Preprocessed image array
    """
    # Load image
    img = keras.utils.load_img(image_path, target_size=target_size)
    img_array = keras.utils.img_to_array(img)
    
    # Expand dimensions for batch
    img_array = np.expand_dims(img_array, axis=0)
    
    # Preprocess for MobileNet V2 (normalize to [-1, 1])
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    return img_array


def preprocess_image_cv2(image_path, target_size=(224, 224)):
    """
    Preprocess image using OpenCV
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        image_path: Path to the image file
        target_size: Target image size (width, height)
    
    Returns:
        Preprocessed image array
    """
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Expand dimensions for batch
    img = np.expand_dims(img, axis=0)
    
    return img


def create_data_generator(data_dir, batch_size=32, target_size=(224, 224),
                          validation_split=0.2, augmentation=True):
    """
    Create data generators for training and validation
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        data_dir: Directory containing training data (organized in class folders)
        batch_size: Batch size for training
        target_size: Target image size
        validation_split: Fraction of data to use for validation
        augmentation: Whether to apply data augmentation
    
    Returns:
        Tuple of (train_generator, validation_generator)
    """
    if augmentation:
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            validation_split=validation_split,
            preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
        )
    else:
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split,
            preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
        )
    
    validation_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split,
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )
    
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    validation_generator = validation_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_generator, validation_generator


def load_image_for_inference(image_path, target_size=(224, 224)):
    """
    Load and preprocess image for inference
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        image_path: Path to the image file
        target_size: Target image size
    
    Returns:
        Preprocessed image array
    """
    return preprocess_image_tf(image_path, target_size)


def decode_predictions_tf(predictions, top=5):
    """
    Decode predictions from TensorFlow model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        predictions: Model predictions array
        top: Number of top predictions to return
    
    Returns:
        List of (class_name, probability) tuples
    """
    # If using ImageNet classes
    try:
        decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=top)
        return decoded[0]
    except:
        # Custom classes - return top predictions
        top_indices = np.argsort(predictions[0])[-top:][::-1]
        results = [(str(i), float(predictions[0][i])) for i in top_indices]
        return results

