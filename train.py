"""
Training Script for MobileNet V2 Classification
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script trains MobileNet V2 model for image classification.
"""

import argparse
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from models.mobilenet_v2 import get_mobilenet_v2_tf
from data_utils import create_data_generator
from model_utils import save_model_tf, evaluate_model_tf


def train_model(data_dir, epochs=50, batch_size=32, validation_split=0.2,
                input_shape=(224, 224, 3), num_classes=None, alpha=1.0,
                save_path='models/mobilenet_v2_trained.h5'):
    """
    Train MobileNet V2 model
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        data_dir: Directory containing training data
        epochs: Number of training epochs
        batch_size: Batch size for training
        validation_split: Fraction of data for validation
        input_shape: Input image shape
        num_classes: Number of classes (auto-detected if None)
        alpha: Width multiplier for MobileNet V2
        save_path: Path to save the trained model
    """
    print("=" * 60)
    print("MobileNet V2 Training Script")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    # Create data generators
    print("\nLoading and preprocessing data...")
    train_gen, val_gen = create_data_generator(
        data_dir,
        batch_size=batch_size,
        target_size=input_shape[:2],
        validation_split=validation_split,
        augmentation=True
    )
    
    # Get number of classes from generator
    if num_classes is None:
        num_classes = train_gen.num_classes
        print(f"Detected {num_classes} classes")
    
    # Build model
    print("\nBuilding MobileNet V2 model...")
    model = get_mobilenet_v2_tf(
        input_shape=input_shape,
        num_classes=num_classes,
        alpha=alpha
    )
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_5_accuracy']
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    metrics = evaluate_model_tf(model, val_gen)
    print(f"Validation Loss: {metrics['loss']:.4f}")
    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")
    
    # Save final model
    print(f"\nSaving model to {save_path}...")
    save_model_tf(model, save_path)
    
    print("\nTraining completed successfully!")
    return model, history


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train MobileNet V2 for image classification')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing training data (organized in class folders)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training (default: 32)')
    parser.add_argument('--validation_split', type=float, default=0.2,
                       help='Fraction of data for validation (default: 0.2)')
    parser.add_argument('--num_classes', type=int, default=None,
                       help='Number of classes (auto-detected if not specified)')
    parser.add_argument('--alpha', type=float, default=1.0,
                       help='Width multiplier for MobileNet V2 (default: 1.0)')
    parser.add_argument('--save_path', type=str, default='models/mobilenet_v2_trained.h5',
                       help='Path to save the trained model')
    
    args = parser.parse_args()
    
    # Check if data directory exists
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found!")
        return
    
    # Train model
    train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        num_classes=args.num_classes,
        alpha=args.alpha,
        save_path=args.save_path
    )


if __name__ == '__main__':
    main()

