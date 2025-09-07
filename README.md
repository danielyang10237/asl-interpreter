# ASL Live Translator

A real-time American Sign Language (ASL) translator that converts live video feed into written and audio English text using computer vision and deep learning.

## Project Overview

This project aims to create a live sign language translator that can:
- Capture real-time video from a webcam
- Detect and track hand gestures and body pose landmarks
- Classify ASL signs using a transformer-based neural network
- Display predicted words with confidence scores
- Support 200+ ASL words including common vocabulary

## Project Structure

```
ASLtranslator/
├── 📁 additional_data/           # Additional training video segments
├── 📁 additional_data_coords/    # Coordinate data for additional videos
├── 📁 beta-iteration/            # Latest model training and evaluation scripts
│   ├── data_augmentation.py     # Image augmentation techniques
│   ├── eval_model.py            # Model evaluation script
│   ├── train_model.py           # Vision Transformer training
│   ├── transfer_data.py         # Data transfer utilities
│   └── translate.py             # Translation inference script
├── 📁 data/                     # Main dataset and metadata
│   ├── videos/                  # Video files from WLASL dataset
│   ├── WLASL_v0.3.json         # WLASL dataset metadata
│   ├── nslt_*.json             # NSLT dataset files
│   └── wlasl_class_list.txt    # Class labels
├── 📁 video_coords/             # Extracted coordinate data
├── 📁 video_metadata/           # Video metadata and splits
├── 📄 webcam.py                 # Main real-time translation script
├── 📄 trainModel.ipynb          # Jupyter notebook for model training
├── 📄 processData.py            # Data preprocessing pipeline
├── 📄 numerizeData.py           # Coordinate extraction from videos
├── 📄 spliceVideo.py            # Video segmentation utilities
├── 📄 downloadData.py           # Dataset download script
├── 📄 findVideo.py              # Video search utilities
├── 📄 vision.pth                # Trained model weights
├── 📄 idx_to_word.json          # Index to word mapping
└── 📄 requirements.txt          # Python dependencies
```

## Technologies Used

### Core Technologies
- **PyTorch**: Deep learning framework for neural network training and inference
- **OpenCV**: Computer vision library for video processing and landmark detection
- **CVZone**: Hand and pose detection using MediaPipe
- **Transformers (Hugging Face)**: Vision Transformer (ViT) for image classification

### Data Processing
- **NumPy**: Numerical computing and array operations
- **Pandas**: Data manipulation and analysis
- **MoviePy**: Video processing and segmentation
- **PIL/Pillow**: Image processing and manipulation

### Dataset
- **WLASL (Word-Level American Sign Language)**: Large-scale ASL video dataset
- **NSLT (Neural Sign Language Translation)**: Additional ASL dataset

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)
- Webcam for real-time translation

## Model Architecture

### Transformer-Based Classifier
The main model uses a custom Transformer architecture:

- **Input**: 168-dimensional feature vectors (pose + hand landmarks)
- **Architecture**: 
  - Input layer: 168 → 128 dimensions
  - Positional encoding for temporal sequences
  - 3-layer Transformer encoder with 4 attention heads
  - Classification head: 128 → 350 classes
- **Training**: 80 epochs with Adam optimizer

### Vision Transformer (Alternative)
- **Model**: `google/vit-base-patch16-224-in21k`
- **Input**: 224x224 RGB images
- **Training**: 5 epochs with data augmentation

### Training a Model
```bash
python processData.py
python numerizeData.py
jupyter notebook trainModel.ipynb
cd beta-iteration
python train_model.py
```

### Data Augmentation
```bash
cd beta-iteration
python data_augmentation.py
```

## Configuration

### Model Parameters
- **Sequence Length**: 3 seconds (sliding window)
- **Inference Interval**: 0.5 seconds
- **Confidence Threshold**: 0.01 (adjustable)
- **Landmarks**: 14 pose + 42 hand (21 per hand)
