# ASL Sign Language Converter

Real-time American Sign Language (A-Z) letter recognition using deep learning with Tkinter GUI. Includes webcam-based live prediction and text-to-ASL animation display.

## Features

- **Live Webcam Prediction**: Real-time ASL letter recognition (A-Z) with confidence scores
- **Text-to-ASL Animation**: Input any text and watch animated ASL letter sequence
- **Dual Interface**: Simultaneous webcam prediction + animation modes
- **CNN Model**: 2-layer convolutional neural network trained on gesture dataset
- **User-Friendly GUI**: Tkinter-based interface with live video feed

## Performance

- Model Accuracy: 94%+ on test dataset
- Training Samples: 1000+ images per class
- Real-time Inference: ~50ms per frame
- Model Size: 2.3MB (efficient for deployment)

## Tech Stack

- Python 3.8+
- TensorFlow/Keras 2.12+
- OpenCV (cv2) 4.8+
- Tkinter (built-in)
- NumPy 1.24+
- Pillow 9.5+

### Prerequisites
- Python 3.8 or higher
- pip package manager


## Usage

### Option 1: Full Application (Recommended)
Webcam prediction + text-to-ASL animation simultaneously


### Option 2: Webcam Only
Simplified interface for just live prediction


### Option 3: Alternative Interface
Different UI layout for webcam prediction


### Option 4: Train Your Own Model
Train on custom ASL dataset


### Option 5: Model Evaluation
Test model performance on test set


## How It Works

### Live Prediction Mode
1. Camera captures video frame
2. Extract Region of Interest (ROI) - green box on screen
3. Preprocess: resize to 64x64, convert to grayscale, normalize
4. Pass through CNN model
5. Return predicted letter with confidence score
6. Display prediction in real-time

### Text-to-ASL Animation
1. User enters text in input field
2. For each character:
   - Load corresponding ASL image (A.png, B.png, etc.)
   - Display with character label
   - Pause for set duration (800ms default)
3. Animate through full text sequence

## Installation Issues

**Issue: Model not found (asl_model.h5)**

**Issue: Webcam not detected**

**Issue: Missing ASL images**





