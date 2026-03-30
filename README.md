# MNIST Digit Recognition

A PyTorch-based Convolutional Neural Network (CNN) for handwritten digit recognition using the MNIST dataset.

## Features

- **CNN Architecture**: 2 convolutional layers + 2 fully connected layers
- **Regularization**: Dropout layers (0.25, 0.5) to prevent overfitting
- **GPU Support**: Automatic CUDA detection and utilization
- **Visualization**: Training progress plots and prediction visualizations
- **Multiple Variants**:
  - `mnist_trainer.py` - Main trainer
  - `simple_mnist_trainer.py` - Simplified version
  - `mnist_trainer_vram.py` - VRAM-optimized version

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+
- matplotlib
- numpy
- tqdm

## Quick Start

### 1. Setup Environment

Run the setup script to create a virtual environment and install dependencies:

```batch
setup.bat
```

Or manually:

```batch
python -m venv mnist_env
mnist_env\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model

```batch
python mnist_trainer.py
```

The script will:
- Download MNIST dataset automatically
- Train the CNN model
- Save the trained model to `mnist_model.pth`
- Generate training progress visualizations

## Project Structure

```
Testing/
├── mnist_trainer.py          # Main training script
├── simple_mnist_trainer.py   # Simplified trainer
├── mnist_trainer_vram.py     # VRAM-optimized trainer
├── mnist_model.pth           # Trained model weights
├── requirements.txt          # Python dependencies
├── setup.bat                 # Setup script
├── README.md                 # This file
├── data/                     # MNIST dataset storage
└── mnist_env/                # Virtual environment (excluded from git)
```

## Model Architecture

```
Input (28x28) → Conv2d(32) → ReLU → Conv2d(64) → ReLU → MaxPool → Dropout(0.25)
              → Flatten → FC(128) → ReLU → Dropout(0.5) → FC(10) → LogSoftmax
```

## Expected Performance

- **Training Accuracy**: ~98-99%
- **Test Accuracy**: ~98-99%
- **Training Time**: ~2-5 minutes per epoch (CPU), faster with GPU

## Usage

After training, use the saved model for predictions:

```python
import torch
import torch.nn as nn

# Load model
model = Net()  # Define the same architecture
model.load_state_dict(torch.load('mnist_model.pth'))
model.eval()

# Make predictions
with torch.no_grad():
    output = model(input_tensor)
    prediction = output.argmax(dim=1)
```

## License

MIT License
