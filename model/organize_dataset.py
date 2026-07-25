#!/usr/bin/env python3
"""
Organize APTOS 2019 Dataset
Moves images from colored_images to diagnosis folders (0-4) based on train.csv
"""

import os
import shutil
import pandas as pd
from pathlib import Path

# Paths
DATA_DIR = Path(r"C:\Users\Yash\Downloads\extracted_archive")
IMAGES_DIR = DATA_DIR / "colored_images"
CSV_FILE = DATA_DIR / "train.csv"
OUTPUT_DIR = DATA_DIR / "organized"

def organize_dataset():
    """Organize images into diagnosis folders"""
    if not IMAGES_DIR.exists():
        print(f"Images directory not found: {IMAGES_DIR}")
        return

    if not CSV_FILE.exists():
        print(f"CSV file not found: {CSV_FILE}")
        return

    # Create output directories
    for i in range(5):
        (OUTPUT_DIR / str(i)).mkdir(parents=True, exist_ok=True)

    # Read CSV
    df = pd.read_csv(CSV_FILE)
    print(f"Loaded {len(df)} labels from CSV")

    moved = 0
    for _, row in df.iterrows():
        id_code = row['id_code']
        diagnosis = row['diagnosis']

        # Find image file
        img_path = IMAGES_DIR / f"{id_code}.png"
        if img_path.exists():
            dst_path = OUTPUT_DIR / str(diagnosis) / f"{id_code}.png"
            shutil.copy2(img_path, dst_path)
            moved += 1
        else:
            print(f"Image not found: {img_path}")

    print(f"Moved {moved} images to {OUTPUT_DIR}")
    print("Organization complete!")

if __name__ == "__main__":
    organize_dataset()