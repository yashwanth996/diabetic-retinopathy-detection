# Diabetic Retinopathy Detection using VGG16

A full-stack web application for detecting diabetic retinopathy from retinal eye images using VGG16 transfer learning.

## Project Structure

```
diabetic-retinopathy-detection/
├── backend/
│   ├── main.py              # FastAPI backend with authentication
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.js          # React main component
│   │   ├── App.css         # Styles
│   │   └── index.js        # Entry point
│   └── package.json        # Node dependencies
├── model/
│   └── train.py            # VGG16 model training script
└── dataset/                # Place retinal images here
    ├── 0/                  # No DR images
    └── 1/                  # DR Present images
```

## Features

- **Binary Classification**: Detects whether a retinal image shows signs of diabetic retinopathy
- **VGG16 Transfer Learning**: Uses pretrained VGG16 model with custom classifier
- **REST API**: FastAPI backend with authentication
- **React Frontend**: Modern UI with sign-up, sign-in, and dashboard
- **Image Augmentation**: Rotation, zoom, and flipping for better generalization

## Installation

### 1. Clone/Create Project

```bash
mkdir diabetic-retinopathy-detection
cd diabetic-retinopathy-detection
```

### 2. Backend Setup

```bash
cd backend
pip install -r requirements.txt
```

### 3. Frontend Setup

```bash
cd frontend
npm install
```

### 4. Dataset Preparation

Create the following directory structure:

```
dataset/
├── 0/    # Put images without diabetic retinopathy here
└── 1/    # Put images with diabetic retinopathy here
```

## Dataset Preparation Guide

### Getting the Dataset

You can obtain retinal images for diabetic retinopathy detection from the following sources:

1. **Kaggle Diabetic Retinopathy Detection Dataset**
   - Visit: https://www.kaggle.com/c/diabetic-retinopathy-detection
   - Download the dataset (requires Kaggle account)
   - Contains labeled retinal images from EyePACS

2. **EyePACS Dataset**
   - Visit: https://www.eyepacs.org/
   - Request access to the dataset
   - Professional retinal image repository

3. **IDRiD (Indian Diabetic Retinopathy Image Dataset)**
   - Available on Kaggle
   - Contains images with severity grades

4. **Sample Datasets for Testing**
   - Search for "diabetic retinopathy sample images" on GitHub
   - Some repositories provide sample images for testing

### Dataset Structure Requirements

The training script expects the following structure:

```
diabetic-retinopathy-detection/
└── dataset/
    ├── 0/  (No Diabetic Retinopathy)
    │   ├── image001.jpg
    │   ├── image002.jpg
    │   └── ...
    └── 1/  (Diabetic Retinopathy Present)
        ├── image101.jpg
        ├── image102.jpg
        └── ...
```

### Image Requirements

- **Format**: JPEG or PNG
- **Size**: Will be automatically resized to 224×224 during training
- **Quality**: Clear, focused retinal images
- **Minimum recommended**: At least 100 images per class (500+ recommended)

### How to Organize Your Images

1. **Download images** from Kaggle or other sources
2. **Separate by label**: 
   - Put images without DR signs in the `0` folder
   - Put images with DR signs in the `1` folder
3. **Naming**: Use any naming convention (original filenames are fine)
4. **Verify**: Ensure images are readable and properly labeled

### Example Script to Organize Images

```python
import os
import shutil

# Create directories
os.makedirs('dataset/0', exist_ok=True)
os.makedirs('dataset/1', exist_ok=True)

# Move images (adjust paths based on your downloaded dataset)
# Assuming you have source folders: no_dr_images/ and dr_images/

source_no_dr = 'path/to/no_dr_images'
source_dr = 'path/to/dr_images'

for filename in os.listdir(source_no_dr):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        shutil.copy(os.path.join(source_no_dr, filename), f'dataset/0/{filename}')

for filename in os.listdir(source_dr):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        shutil.copy(os.path.join(source_dr, filename), f'dataset/1/{filename}')

print(f"No DR images: {len(os.listdir('dataset/0'))}")
print(f"DR images: {len(os.listdir('dataset/1'))}")
```

### Data Augmentation

The training script includes automatic data augmentation:
- Rotation (±20 degrees)
- Width/Height shift (20%)
- Shear transformation (20%)
- Zoom (20%)
- Horizontal flip
- This helps prevent overfitting with small datasets

## Quick Start (Generate Sample Data)

If you don't have a dataset, you can generate synthetic retinal images for testing:

```bash
cd model
python generate_sample_images.py
```

This will create 25 images per class (50 total) in the dataset folder.

## Full Setup Steps

### 1. Generate or Prepare Dataset

```bash
cd model
python train.py
```

This will:
- Load VGG16 pretrained on ImageNet
- Fine-tune with your dataset
- Save the trained model as `dr_vgg16.h5` in the backend folder

### Step 2: Start the Backend

```bash
cd backend
python main.py
```

The API will run at `http://localhost:8000`

### Step 3: Start the Frontend

```bash
cd frontend
npm start
```

The frontend will open at `http://localhost:3000`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Root endpoint |
| POST | `/signup` | Register new user |
| POST | `/token` | Login and get token |
| POST | `/predict` | Upload image for prediction |
| GET | `/user/me` | Get current user info |
| GET | `/health` | Health check |

## Prediction Output

```json
{
  "prediction": 0,
  "confidence": 95.5,
  "message": "No Diabetic Retinopathy Detected",
  "timestamp": "2024-01-15T10:30:00.000000"
}
```

- **prediction**: 0 = No DR, 1 = DR Present
- **confidence**: Confidence percentage
- **message**: Human-readable result

## Model Details

- **Base Model**: VGG16 (pretrained on ImageNet)
- **Input Size**: 224×224 pixels
- **Normalization**: Pixel values divided by 255
- **Custom Classifier**:
  - Flatten layer
  - Dense (256 units, ReLU)
  - Dropout (0.5)
  - Dense (128 units, ReLU)
  - Dropout (0.3)
  - Dense (1 unit, Sigmoid)
- **Optimizer**: Adam (lr=0.0001)
- **Loss**: Binary Crossentropy

## Technologies Used

- **Backend**: FastAPI, TensorFlow, Keras, SQLite
- **Frontend**: React, React Router, Axios
- **Model**: VGG16 (Transfer Learning)
- **Authentication**: bcrypt password hashing

## License

This project is for educational purposes.
