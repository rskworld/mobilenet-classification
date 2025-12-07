# MobileNet V2 for Mobile Image Classification

<!--
Project: MobileNet V2 for Mobile Image Classification
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
Description: MobileNet V2 architecture optimized for mobile and edge devices
-->

## Description

This project implements MobileNet V2, a lightweight CNN architecture designed for mobile and embedded vision applications. It uses inverted residual blocks with linear bottlenecks to reduce computational cost while maintaining accuracy. Perfect for real-time image classification on resource-constrained devices.

## Features

- **Complete MobileNet V2 Implementation**: Both TensorFlow/Keras and PyTorch versions
- **Inverted Residual Blocks**: Efficient architecture with linear bottlenecks
- **Pre-trained Model Support**: Works with ImageNet weights out of the box
- **Real-time Inference**: Single image and webcam classification
- **Training Pipeline**: Complete training script with callbacks and validation
- **Data Utilities**: Data loading, preprocessing, and augmentation
- **Model Management**: Save, load, and convert models (including TFLite)
- **Visualization Tools**: Training history, predictions, and feature maps
- **Benchmarking**: Performance comparison across configurations
- **Sample Data Generator**: Create synthetic datasets for testing
- **Jupyter Notebook**: Interactive tutorial with step-by-step guide
- **Demo Scripts**: Quick start and example usage

## Technologies

- Python 3.7+
- TensorFlow 2.10+
- PyTorch 1.12+ (optional)
- Keras 2.10+
- NumPy, Pillow, Matplotlib, OpenCV
- Jupyter Notebook

## Installation

1. Clone the repository:
```bash
git clone https://github.com/rskworld/mobilenet-classification.git
cd mobilenet-classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Run setup script for automated setup:
```bash
python setup.py
```

## Quick Start

### Test Installation
```bash
python quick_start.py
```

### Run Demo (No Training Required)
```bash
python demo.py
```

### Create Sample Data
```bash
python create_sample_data.py
```

## Usage

### Training

Train MobileNet V2 on your dataset:
```bash
python train.py --data_dir path/to/your/data --epochs 50 --batch_size 32
```

**Training Arguments:**
- `--data_dir`: Directory with class subfolders (required)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--validation_split`: Validation split ratio (default: 0.2)
- `--num_classes`: Number of classes (auto-detected if not specified)
- `--alpha`: Width multiplier 0.35-1.4 (default: 1.0)
- `--save_path`: Path to save model (default: models/mobilenet_v2_trained.h5)

**Or use the Jupyter notebook:**
```bash
jupyter notebook mobilenet_v2_classification.ipynb
```

### Inference

**Classify a single image (uses pre-trained ImageNet model if no model specified):**
```bash
python inference.py --image path/to/image.jpg
```

**Use custom trained model:**
```bash
python inference.py --model_path models/mobilenet_v2_trained.h5 --image path/to/image.jpg
```

**Real-time webcam classification:**
```bash
python inference.py --webcam
```

**Inference Arguments:**
- `--model_path`: Path to trained model (optional, uses ImageNet if not provided)
- `--image`: Path to image file
- `--webcam`: Use webcam for real-time classification
- `--top`: Number of top predictions to show (default: 5)
- `--class_names`: Path to file with class names (one per line)

### Visualization

**Plot training history:**
```python
from visualize import plot_training_history
plot_training_history(history)
```

**Visualize predictions:**
```python
from visualize import visualize_predictions
visualize_predictions(model, 'image.jpg', top=5)
```

**Compare models:**
```python
from visualize import plot_model_comparison
models_info = [
    {'name': 'MobileNet V2 (α=0.5)', 'params': 2000000, 'size_mb': 8, 'accuracy': 0.92},
    {'name': 'MobileNet V2 (α=1.0)', 'params': 3500000, 'size_mb': 14, 'accuracy': 0.95},
]
plot_model_comparison(models_info)
```

### Benchmarking

Compare different model configurations:
```bash
python benchmark.py
```

### Mobile Deployment

Convert model to TensorFlow Lite:
```python
from model_utils import convert_to_tflite
convert_to_tflite(model, 'models/mobilenet_v2.tflite', quantize=True)
```

## Project Structure

```
mobilenet-classification/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── config.py                          # Configuration settings
├── PROJECT_SUMMARY.md                 # Project summary
│
├── Core Implementation
│   ├── models/
│   │   ├── __init__.py
│   │   └── mobilenet_v2.py           # MobileNet V2 (TensorFlow & PyTorch)
│   ├── train.py                       # Training script
│   ├── inference.py                   # Inference script
│   ├── data_utils.py                  # Data loading & preprocessing
│   └── model_utils.py                 # Model save/load/convert utilities
│
├── Setup & Testing
│   ├── setup.py                       # Automated setup script
│   ├── quick_start.py                 # Test installation
│   ├── demo.py                        # Quick demo with pre-trained model
│   └── create_sample_data.py          # Generate sample dataset
│
├── Advanced Tools
│   ├── benchmark.py                   # Performance benchmarking
│   ├── visualize.py                  # Visualization utilities
│   └── example_usage.py               # Code examples
│
└── Documentation
    └── mobilenet_v2_classification.ipynb  # Jupyter notebook tutorial
```

## Key Scripts

| Script | Description |
|--------|-------------|
| `train.py` | Train MobileNet V2 on custom dataset |
| `inference.py` | Classify images or use webcam (works with pre-trained model) |
| `demo.py` | Quick demo with pre-trained ImageNet model |
| `quick_start.py` | Test if everything is installed correctly |
| `create_sample_data.py` | Generate synthetic or CIFAR-10 sample data |
| `benchmark.py` | Compare different model configurations |
| `visualize.py` | Visualization tools for training and predictions |
| `setup.py` | Automated project setup |
| `example_usage.py` | Example code snippets |

## Model Architecture

MobileNet V2 features:
- **Input**: 224×224×3 images
- **Architecture**: Inverted residual blocks with linear bottlenecks
- **Width Multiplier (α)**: Adjustable from 0.35 to 1.4
  - α=0.35: ~1.7M parameters, ~7 MB
  - α=0.5: ~2.0M parameters, ~8 MB
  - α=0.75: ~2.6M parameters, ~10 MB
  - α=1.0: ~3.5M parameters, ~14 MB (default)
- **Output**: Classification scores for N classes

## Examples

### Example 1: Use Pre-trained Model
```python
import tensorflow as tf
from data_utils import preprocess_image_tf, decode_predictions_tf

# Load pre-trained model
model = tf.keras.applications.MobileNetV2(weights='imagenet')

# Classify image
img_array = preprocess_image_tf('your_image.jpg')
predictions = model.predict(img_array)
results = decode_predictions_tf(predictions, top=5)

for class_name, score in results:
    print(f"{class_name}: {score:.4f}")
```

### Example 2: Custom Model
```python
from models.mobilenet_v2 import get_mobilenet_v2_tf

# Create model with custom settings
model = get_mobilenet_v2_tf(
    input_shape=(224, 224, 3),
    num_classes=10,
    alpha=0.75  # Smaller model
)
```

### Example 3: Transfer Learning
```python
import tensorflow as tf
from tensorflow import keras

# Load pre-trained base
base_model = tf.keras.applications.MobileNetV2(
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Add custom head
inputs = keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dense(128, activation='relu')(x)
outputs = keras.layers.Dense(10, activation='softmax')(x)

model = keras.Model(inputs, outputs)
```

## Performance

MobileNet V2 on ImageNet:
- **Top-1 Accuracy**: ~72%
- **Top-5 Accuracy**: ~91%
- **Parameters**: ~3.5M (α=1.0)
- **Model Size**: ~14 MB
- **Inference Speed**: ~10-15 ms on modern GPU, ~30-50 ms on CPU

## Troubleshooting

**Import Errors:**
```bash
pip install -r requirements.txt
```

**GPU Not Detected:**
```bash
pip install tensorflow-gpu
```

**Out of Memory:**
Reduce batch size: `--batch_size 16`

**Model Not Found:**
Train first: `python train.py --data_dir your_data`

## Configuration

Edit `config.py` to customize:
- Model parameters (input shape, classes, alpha)
- Training settings (batch size, epochs, learning rate)
- Data augmentation parameters
- Paths and directories

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This project is provided as-is for educational and research purposes.

## Author

**RSK World**
- Website: https://rskworld.in
- Email: help@rskworld.in
- Phone: +91 93305 39277

## Support

For questions, issues, or contributions, please contact:
- **Website**: https://rskworld.in
- **Email**: help@rskworld.in
- **Phone**: +91 93305 39277
