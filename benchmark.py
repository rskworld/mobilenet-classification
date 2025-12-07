"""
Benchmarking Script for MobileNet V2
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script benchmarks MobileNet V2 performance across different configurations.
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from models.mobilenet_v2 import get_mobilenet_v2_tf


def benchmark_inference(model, num_iterations=100, batch_size=1):
    """
    Benchmark inference speed
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras model to benchmark
        num_iterations: Number of inference iterations
        batch_size: Batch size for inference
    
    Returns:
        Dictionary with benchmark results
    """
    # Create dummy input
    dummy_input = np.random.rand(batch_size, 224, 224, 3).astype(np.float32)
    
    # Warmup
    _ = model.predict(dummy_input, verbose=0)
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_iterations):
        _ = model.predict(dummy_input, verbose=0)
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / num_iterations
    fps = 1.0 / avg_time if avg_time > 0 else 0
    
    return {
        'total_time': total_time,
        'avg_time': avg_time,
        'fps': fps,
        'iterations': num_iterations
    }


def benchmark_model_size(model):
    """
    Calculate model size and parameters
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    
    Args:
        model: Keras model
    
    Returns:
        Dictionary with size information
    """
    params = model.count_params()
    size_mb = params * 4 / 1024 / 1024  # Assuming float32 (4 bytes)
    size_kb = size_mb * 1024
    
    return {
        'parameters': params,
        'size_mb': size_mb,
        'size_kb': size_kb
    }


def compare_models():
    """
    Compare different MobileNet V2 configurations
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("=" * 60)
    print("MobileNet V2 Benchmarking")
    print("Author: RSK World - https://rskworld.in")
    print("=" * 60)
    
    alphas = [0.35, 0.5, 0.75, 1.0]
    results = []
    
    print("\nBenchmarking different width multipliers...")
    print("-" * 60)
    
    for alpha in alphas:
        print(f"\nTesting alpha={alpha}...")
        
        # Build model
        model = get_mobilenet_v2_tf(
            input_shape=(224, 224, 3),
            num_classes=1000,
            alpha=alpha
        )
        
        # Get model size
        size_info = benchmark_model_size(model)
        
        # Benchmark inference
        print("  Running inference benchmark...")
        inference_info = benchmark_inference(model, num_iterations=50)
        
        results.append({
            'alpha': alpha,
            'parameters': size_info['parameters'],
            'size_mb': size_info['size_mb'],
            'avg_time_ms': inference_info['avg_time'] * 1000,
            'fps': inference_info['fps']
        })
        
        print(f"  Parameters: {size_info['parameters']:,}")
        print(f"  Size: {size_info['size_mb']:.2f} MB")
        print(f"  Avg Inference Time: {inference_info['avg_time']*1000:.2f} ms")
        print(f"  FPS: {inference_info['fps']:.2f}")
    
    # Print comparison table
    print("\n" + "=" * 60)
    print("Comparison Results")
    print("=" * 60)
    print(f"{'Alpha':<10} {'Params':<15} {'Size (MB)':<12} {'Time (ms)':<12} {'FPS':<10}")
    print("-" * 60)
    
    for r in results:
        print(f"{r['alpha']:<10.2f} {r['parameters']:<15,} {r['size_mb']:<12.2f} "
              f"{r['avg_time_ms']:<12.2f} {r['fps']:<10.2f}")
    
    print("=" * 60)
    
    return results


def benchmark_with_pretrained():
    """
    Benchmark pre-trained MobileNet V2
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    print("\n" + "=" * 60)
    print("Pre-trained MobileNet V2 Benchmark")
    print("=" * 60)
    
    # Load pre-trained model
    model = tf.keras.applications.MobileNetV2(
        weights='imagenet',
        input_shape=(224, 224, 3)
    )
    
    # Get model info
    size_info = benchmark_model_size(model)
    print(f"\nModel Parameters: {size_info['parameters']:,}")
    print(f"Model Size: {size_info['size_mb']:.2f} MB")
    
    # Benchmark inference
    print("\nBenchmarking inference speed...")
    inference_info = benchmark_inference(model, num_iterations=100)
    
    print(f"\nAverage Inference Time: {inference_info['avg_time']*1000:.2f} ms")
    print(f"FPS: {inference_info['fps']:.2f}")
    print(f"Total Time ({inference_info['iterations']} iterations): {inference_info['total_time']:.2f} s")
    
    return {
        'size_info': size_info,
        'inference_info': inference_info
    }


def main():
    """Main benchmarking function"""
    print("Starting MobileNet V2 benchmarks...\n")
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPU Available: {len(gpus)} device(s)")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
    else:
        print("GPU Not Available - Using CPU")
    
    print()
    
    # Run benchmarks
    compare_models()
    benchmark_with_pretrained()
    
    print("\nBenchmarking completed!")


if __name__ == "__main__":
    main()

