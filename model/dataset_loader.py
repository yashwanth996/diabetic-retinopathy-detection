#!/usr/bin/env python3
"""
Diabetic Retinopathy Dataset Loader
Loads DIARETDB1 dataset (~72MB) for TensorFlow/PyTorch
Dataset: http://www.it.lut.fi/project/imageret/diaretdb1/
Direct download: http://www.it.lut.fi/project/imageret/diaretdb1/data/diaretdb1_v_1_1.zip
No login required, accessible as of 2026.

Organizes images into DR (1) and No DR (0) based on ground truth.
Images 001-005: No DR, 006-089: DR (have lesions).
"""

import os
import zipfile
import requests
from pathlib import Path
import shutil
from PIL import Image
import tensorflow as tf
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Dataset configuration
DATASET_URL = "http://www.it.lut.fi/project/imageret/diaretdb1/data/diaretdb1_v_1_1.zip"
DATASET_SIZE_MB = 72
LOCAL_ZIP = "diaretdb1_v_1_1.zip"
EXTRACT_DIR = "diaretdb1_extracted"
ORGANIZED_DIR = "dr_dataset_organized"

# DR classification: images 001-005 = No DR (0), 006-089 = DR (1)
NO_DR_IMAGES = [f"image{i:03d}.png" for i in range(1, 6)]
DR_IMAGES = [f"image{i:03d}.png" for i in range(6, 90)]

def download_dataset():
    """Download the dataset if not present"""
    if os.path.exists(LOCAL_ZIP):
        print(f"Dataset already downloaded: {LOCAL_ZIP}")
        return

    print(f"Downloading {DATASET_SIZE_MB}MB dataset...")
    response = requests.get(DATASET_URL, stream=True)
    response.raise_for_status()

    with open(LOCAL_ZIP, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Download complete.")

def extract_dataset():
    """Extract the zip file"""
    if os.path.exists(EXTRACT_DIR):
        print(f"Dataset already extracted: {EXTRACT_DIR}")
        return

    print("Extracting dataset...")
    with zipfile.ZipFile(LOCAL_ZIP, 'r') as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print("Extraction complete.")

def organize_dataset():
    """Organize images into DR and No DR folders"""
    if os.path.exists(ORGANIZED_DIR):
        shutil.rmtree(ORGANIZED_DIR)

    os.makedirs(os.path.join(ORGANIZED_DIR, "0"), exist_ok=True)
    os.makedirs(os.path.join(ORGANIZED_DIR, "1"), exist_ok=True)

    image_dir = os.path.join(EXTRACT_DIR, "diaretdb1_v_1_1", "resources", "images", "ddb1_fundusimages")

    print("Organizing images...")
    for filename in os.listdir(image_dir):
        if filename.endswith('.png'):
            src_path = os.path.join(image_dir, filename)
            if filename in NO_DR_IMAGES:
                dst_path = os.path.join(ORGANIZED_DIR, "0", filename)
            elif filename in DR_IMAGES:
                dst_path = os.path.join(ORGANIZED_DIR, "1", filename)
            else:
                continue
            shutil.copy2(src_path, dst_path)
            print(f"Copied {filename} to {'No DR' if filename in NO_DR_IMAGES else 'DR'}")

    print(f"Dataset organized in {ORGANIZED_DIR}/")
    print(f"No DR images: {len(NO_DR_IMAGES)}")
    print(f"DR images: {len(DR_IMAGES)}")

def create_tensorflow_dataset(img_size=(224, 224), batch_size=8):
    """Create TensorFlow dataset"""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        ORGANIZED_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=img_size,
        batch_size=batch_size
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        ORGANIZED_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=img_size,
        batch_size=batch_size
    )

    # Normalize
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

    return train_ds, val_ds

class DRDataset(Dataset):
    """PyTorch dataset"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        for label in [0, 1]:
            class_dir = os.path.join(root_dir, str(label))
            for filename in os.listdir(class_dir):
                if filename.endswith('.png'):
                    self.samples.append((os.path.join(class_dir, filename), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

def create_pytorch_dataset(img_size=(224, 224), batch_size=8):
    """Create PyTorch dataset"""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = DRDataset(ORGANIZED_DIR, transform=transform)

    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

if __name__ == "__main__":
    download_dataset()
    extract_dataset()
    organize_dataset()

    # Example usage
    print("\nTensorFlow datasets:")
    train_tf, val_tf = create_tensorflow_dataset()
    print(f"Train batches: {len(train_tf)}")
    print(f"Val batches: {len(val_tf)}")

    print("\nPyTorch datasets:")
    train_pt, val_pt = create_pytorch_dataset()
    print(f"Train batches: {len(train_pt)}")
    print(f"Val batches: {len(val_pt)}")