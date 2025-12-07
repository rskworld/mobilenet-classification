"""
MobileNet V2 Architecture Implementation
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module implements the MobileNet V2 architecture with inverted residual blocks
and linear bottlenecks for efficient mobile image classification.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import torch
import torch.nn as nn


class MobileNetV2_TensorFlow:
    """
    MobileNet V2 implementation using TensorFlow/Keras
    
    MobileNet V2 uses inverted residual blocks with linear bottlenecks
    to achieve high accuracy with low computational cost.
    """
    
    def __init__(self, input_shape=(224, 224, 3), num_classes=1000, alpha=1.0):
        """
        Initialize MobileNet V2 model
        
        Args:
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of output classes
            alpha: Width multiplier for the network (0.35, 0.5, 0.75, 1.0, 1.3, 1.4)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.alpha = alpha
        
    def _inverted_residual_block(self, x, filters, stride, expansion_factor, block_id):
        """
        Inverted residual block with linear bottleneck
        
        Args:
            x: Input tensor
            filters: Number of output filters
            stride: Stride for depthwise convolution
            expansion_factor: Expansion factor for the block
            block_id: Block identifier
        """
        in_channels = x.shape[-1]
        expanded_channels = int(in_channels * expansion_factor)
        residual = x  # Store input for residual connection
        
        # Expansion phase (1x1 conv)
        if expansion_factor != 1:
            x = layers.Conv2D(
                expanded_channels,
                kernel_size=1,
                padding='same',
                use_bias=False,
                name=f'expanded_conv_{block_id}_expand'
            )(x)
            x = layers.BatchNormalization(name=f'expanded_conv_{block_id}_expand_bn')(x)
            x = layers.ReLU6(name=f'expanded_conv_{block_id}_expand_relu')(x)
        
        # Depthwise convolution
        x = layers.DepthwiseConv2D(
            kernel_size=3,
            strides=stride,
            padding='same',
            use_bias=False,
            name=f'expanded_conv_{block_id}_depthwise'
        )(x)
        x = layers.BatchNormalization(name=f'expanded_conv_{block_id}_depthwise_bn')(x)
        x = layers.ReLU6(name=f'expanded_conv_{block_id}_depthwise_relu')(x)
        
        # Projection phase (1x1 conv with linear activation)
        x = layers.Conv2D(
            filters,
            kernel_size=1,
            padding='same',
            use_bias=False,
            name=f'expanded_conv_{block_id}_project'
        )(x)
        x = layers.BatchNormalization(name=f'expanded_conv_{block_id}_project_bn')(x)
        
        # Residual connection if stride is 1 and channels match
        if stride == 1 and in_channels == filters:
            x = layers.Add(name=f'expanded_conv_{block_id}_add')([residual, x])
        
        return x
    
    def build_model(self):
        """
        Build MobileNet V2 model architecture
        
        Returns:
            Keras Model instance
        """
        inputs = keras.Input(shape=self.input_shape)
        
        # First layer
        x = layers.Conv2D(
            int(32 * self.alpha),
            kernel_size=3,
            strides=2,
            padding='same',
            use_bias=False,
            name='Conv1'
        )(inputs)
        x = layers.BatchNormalization(name='bn_Conv1')(x)
        x = layers.ReLU6(name='Conv1_relu')(x)
        
        # Inverted residual blocks configuration
        # [expansion_factor, filters, repeats, stride]
        inverted_residual_config = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        block_id = 0
        for expansion, filters, repeats, stride in inverted_residual_config:
            filters = int(filters * self.alpha)
            
            for i in range(repeats):
                if i == 0:
                    x = self._inverted_residual_block(
                        x, filters, stride, expansion, block_id
                    )
                else:
                    x = self._inverted_residual_block(
                        x, filters, 1, expansion, block_id
                    )
                block_id += 1
        
        # Final layers
        x = layers.Conv2D(
            int(1280 * self.alpha),
            kernel_size=1,
            padding='same',
            use_bias=False,
            name='Conv_1'
        )(x)
        x = layers.BatchNormalization(name='Conv_1_bn')(x)
        x = layers.ReLU6(name='out_relu')(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Classification head
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        model = Model(inputs, outputs, name='mobilenet_v2')
        return model


class MobileNetV2_PyTorch(nn.Module):
    """
    MobileNet V2 implementation using PyTorch
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    
    def __init__(self, num_classes=1000, width_mult=1.0):
        """
        Initialize MobileNet V2 model
        
        Args:
            num_classes: Number of output classes
            width_mult: Width multiplier for the network
        """
        super(MobileNetV2_PyTorch, self).__init__()
        self.num_classes = num_classes
        self.width_mult = width_mult
        
        # First layer
        first_channel = int(32 * width_mult)
        self.first_conv = nn.Sequential(
            nn.Conv2d(3, first_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(first_channel),
            nn.ReLU6(inplace=True)
        )
        
        # Inverted residual blocks
        inverted_residual_config = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        self.inverted_residual_blocks = nn.ModuleList()
        in_channels = first_channel
        
        for expansion, out_channels, repeats, stride in inverted_residual_config:
            out_channels = int(out_channels * width_mult)
            for i in range(repeats):
                if i == 0:
                    self.inverted_residual_blocks.append(
                        self._make_inverted_residual(in_channels, out_channels, stride, expansion)
                    )
                else:
                    self.inverted_residual_blocks.append(
                        self._make_inverted_residual(in_channels, out_channels, 1, expansion)
                    )
                in_channels = out_channels
        
        # Final layers
        last_channel = int(1280 * width_mult)
        self.last_conv = nn.Sequential(
            nn.Conv2d(in_channels, last_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(last_channel),
            nn.ReLU6(inplace=True)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(last_channel, num_classes)
        )
    
    def _make_inverted_residual(self, in_channels, out_channels, stride, expansion):
        """Create inverted residual block"""
        hidden_channels = int(in_channels * expansion)
        
        layers_list = []
        
        # Expansion phase
        if expansion != 1:
            layers_list.extend([
                nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU6(inplace=True)
            ])
        
        # Depthwise convolution
        layers_list.extend([
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, 
                     groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True)
        ])
        
        # Projection phase
        layers_list.extend([
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        return nn.Sequential(*layers_list)
    
    def forward(self, x):
        """Forward pass"""
        x = self.first_conv(x)
        
        for block in self.inverted_residual_blocks:
            x = block(x)
        
        x = self.last_conv(x)
        x = self.classifier(x)
        
        return x


def get_mobilenet_v2_tf(input_shape=(224, 224, 3), num_classes=1000, alpha=1.0):
    """
    Get MobileNet V2 model (TensorFlow/Keras)
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    mobilenet = MobileNetV2_TensorFlow(input_shape, num_classes, alpha)
    return mobilenet.build_model()


def get_mobilenet_v2_torch(num_classes=1000, width_mult=1.0):
    """
    Get MobileNet V2 model (PyTorch)
    
    Author: RSK World
    Website: https://rskworld.in
    Email: help@rskworld.in
    Phone: +91 93305 39277
    """
    return MobileNetV2_PyTorch(num_classes, width_mult)

