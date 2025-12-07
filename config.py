"""
Configuration File for MobileNet V2 Project
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This file contains configuration settings for the project.
"""

# Model Configuration
MODEL_CONFIG = {
    'input_shape': (224, 224, 3),
    'num_classes': 1000,  # ImageNet classes (change for custom dataset)
    'alpha': 1.0,  # Width multiplier (0.35, 0.5, 0.75, 1.0, 1.3, 1.4)
    'weights': 'imagenet',  # 'imagenet' or None
}

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'validation_split': 0.2,
    'data_augmentation': True,
}

# Data Augmentation Configuration
AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'horizontal_flip': True,
    'zoom_range': 0.2,
    'fill_mode': 'nearest',
}

# Paths Configuration
PATHS = {
    'models_dir': 'models',
    'data_dir': 'sample_data',
    'outputs_dir': 'outputs',
    'logs_dir': 'logs',
}

# Inference Configuration
INFERENCE_CONFIG = {
    'top_k': 5,
    'confidence_threshold': 0.5,
    'input_size': (224, 224),
}

# Mobile Optimization Configuration
MOBILE_CONFIG = {
    'quantize': True,
    'optimize_for_size': True,
    'target_platform': 'mobile',  # 'mobile', 'edge', 'server'
}

# Benchmark Configuration
BENCHMARK_CONFIG = {
    'num_iterations': 100,
    'batch_size': 1,
    'warmup_iterations': 10,
}

