"""
Example Usage Scripts
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This file contains example code snippets for common use cases.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image


def example_1_pretrained_classification():
    """
    Example 1: Use pre-trained MobileNet V2 for ImageNet classification
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("Example 1: Pre-trained ImageNet Classification")
    print("-" * 60)
    
    # Load pre-trained model
    model = tf.keras.applications.MobileNetV2(weights='imagenet')
    
    # Load and preprocess image
    # image_path = 'your_image.jpg'
    # img = keras.utils.load_img(image_path, target_size=(224, 224))
    # img_array = keras.utils.img_to_array(img)
    # img_array = np.expand_dims(img_array, axis=0)
    # img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # For demo, create random image
    img_array = np.random.rand(1, 224, 224, 3).astype(np.float32)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # Predict
    predictions = model.predict(img_array, verbose=0)
    
    # Decode predictions
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=5)[0]
    
    print("\nTop 5 Predictions:")
    for i, (class_id, class_name, score) in enumerate(decoded, 1):
        print(f"  {i}. {class_name}: {score:.4f} ({score*100:.2f}%)")
    
    return model


def example_2_custom_training():
    """
    Example 2: Train MobileNet V2 on custom dataset
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\nExample 2: Custom Training")
    print("-" * 60)
    
    from models.mobilenet_v2 import get_mobilenet_v2_tf
    from data_utils import create_data_generator
    
    # Build model
    model = get_mobilenet_v2_tf(
        input_shape=(224, 224, 3),
        num_classes=5,  # Your number of classes
        alpha=1.0
    )
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Create data generators
    # train_gen, val_gen = create_data_generator(
    #     'your_data_dir',
    #     batch_size=32,
    #     target_size=(224, 224),
    #     validation_split=0.2
    # )
    
    # Train
    # history = model.fit(
    #     train_gen,
    #     epochs=50,
    #     validation_data=val_gen
    # )
    
    print("Model created and ready for training")
    print("Uncomment the training code above to train on your dataset")
    
    return model


def example_3_transfer_learning():
    """
    Example 3: Transfer learning with MobileNet V2
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\nExample 3: Transfer Learning")
    print("-" * 60)
    
    # Load pre-trained base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Add custom classification head
    inputs = keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation='relu')(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(5, activation='softmax')(x)  # 5 classes
    
    model = keras.Model(inputs, outputs)
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Transfer learning model created")
    print("Base model is frozen, only top layers will be trained")
    
    return model


def example_4_mobile_deployment():
    """
    Example 4: Convert to TFLite for mobile deployment
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\nExample 4: Mobile Deployment (TFLite)")
    print("-" * 60)
    
    from model_utils import convert_to_tflite
    
    # Load or create model
    model = tf.keras.applications.MobileNetV2(weights='imagenet')
    
    # Convert to TFLite
    convert_to_tflite(
        model,
        'models/mobilenet_v2.tflite',
        quantize=True  # Quantization reduces model size
    )
    
    print("Model converted to TFLite format")
    print("Model saved to: models/mobilenet_v2.tflite")
    print("Ready for mobile deployment!")


def example_5_different_widths():
    """
    Example 5: Compare different width multipliers
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\nExample 5: Different Width Multipliers")
    print("-" * 60)
    
    from models.mobilenet_v2 import get_mobilenet_v2_tf
    
    alphas = [0.35, 0.5, 0.75, 1.0]
    
    print(f"{'Alpha':<10} {'Parameters':<15} {'Size (MB)':<15}")
    print("-" * 40)
    
    for alpha in alphas:
        model = get_mobilenet_v2_tf(
            input_shape=(224, 224, 3),
            num_classes=1000,
            alpha=alpha
        )
        params = model.count_params()
        size_mb = params * 4 / 1024 / 1024
        print(f"{alpha:<10.2f} {params:<15,} {size_mb:<15.2f}")


def main():
    """Run all examples"""
    print("=" * 60)
    print("MobileNet V2 - Example Usage")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    try:
        example_1_pretrained_classification()
        example_2_custom_training()
        example_3_transfer_learning()
        example_5_different_widths()
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
        print("\nNote: Some examples show code structure.")
        print("Uncomment and modify as needed for your use case.")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure all dependencies are installed:")
        print("  pip install -r requirements.txt")


if __name__ == "__main__":
    main()

