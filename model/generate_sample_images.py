#!/usr/bin/env python3
"""
Generate Sample Retinal Images for Testing
Creates synthetic retinal-like images for quick testing
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random

def create_retinal_image(class_label, size=(224, 224)):
    """
    Create a synthetic retinal-like image
    
    Args:
        class_label: 0 = No DR, 1 = DR Present
        size: Image size (width, height)
    
    Returns:
        PIL Image
    """
    # Create a base retinal-like image
    img = Image.new('RGB', size, color=(20, 10, 5))  # Dark reddish-brown background
    
    draw = ImageDraw.Draw(img)
    
    # Draw blood vessels (common in retinal images)
    center_x, center_y = size[0] // 2, size[1] // 2
    
    # Draw optic disc (bright circular area)
    optic_disc_radius = size[0] // 6
    draw.ellipse(
        [center_x - optic_disc_radius, center_y - optic_disc_radius,
         center_x + optic_disc_radius, center_y + optic_disc_radius],
        fill=(255, 220, 180)
    )
    
    # Draw blood vessels radiating from optic disc
    for i in range(8):
        angle = (i * 45 + random.randint(-10, 10)) * 3.14159 / 180
        vessel_length = random.randint(size[0]//4, size[0]//2)
        
        end_x = center_x + int(vessel_length * np.cos(angle))
        end_y = center_y + int(vessel_length * np.sin(angle))
        
        # Varying vessel thickness
        width = random.randint(2, 6)
        
        # Main vessels (darker red)
        vessel_color = (180, 50, 50) if class_label == 0 else (200, 80, 80)
        
        # Draw vessel
        draw.line(
            [center_x, center_y, end_x, end_y],
            fill=vessel_color,
            width=width
        )
    
    # Add exudates (bright yellow-white spots) for DR class
    if class_label == 1:
        num_exudates = random.randint(5, 15)
        for _ in range(num_exudates):
            ex_x = random.randint(20, size[0] - 20)
            ex_y = random.randint(20, size[1] - 20)
            ex_radius = random.randint(4, 15)
            draw.ellipse(
                [ex_x - ex_radius, ex_y - ex_radius,
                 ex_x + ex_radius, ex_y + ex_radius],
                fill=(255, 255, 200)
            )

    # Add hemorrhages (dark red spots) for DR class
    if class_label == 1:
        num_hemorrhages = random.randint(4, 10)
        for _ in range(num_hemorrhages):
            hx = random.randint(30, size[0] - 30)
            hy = random.randint(30, size[1] - 30)
            h_radius = random.randint(3, 8)
            draw.ellipse(
                [hx - h_radius, hy - h_radius,
                 hx + h_radius, hy + h_radius],
                fill=(100, 20, 20)
            )
    
    # Add some noise/variation
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    
    # Add random darkening at edges (vignette effect)
    draw = ImageDraw.Draw(img)
    for i in range(20):
        alpha = i * 2
        draw.ellipse(
            [i * size[0] // 40, i * size[1] // 40,
             size[0] - i * size[0] // 40, size[1] - i * size[1] // 40],
            outline=(0, 0, 0, alpha)
        )
    
    return img

def generate_dataset(num_images_per_class=50, output_dir='dataset'):
    """
    Generate a synthetic dataset for testing
    
    Args:
        num_images_per_class: Number of images per class
        output_dir: Output directory for images
    """
    # Create directories
    os.makedirs(os.path.join(output_dir, '0'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, '1'), exist_ok=True)
    
    print(f"Generating {num_images_per_class} images per class...")
    
    # Generate No DR images (class 0)
    for i in range(num_images_per_class):
        img = create_retinal_image(class_label=0)
        img.save(os.path.join(output_dir, '0', f'no_dr_{i:04d}.jpg'), quality=85)
        
        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{num_images_per_class} No DR images")
    
    print(f"Generated {num_images_per_class} No DR images in {output_dir}/0/")

    # Generate DR images (class 1)
    for i in range(num_images_per_class):
        img = create_retinal_image(class_label=1)
        img.save(os.path.join(output_dir, '1', f'dr_{i:04d}.jpg'), quality=85)

        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{num_images_per_class} DR images")

    print(f"Generated {num_images_per_class} DR images in {output_dir}/1/")
    print(f"\nDataset ready! Total images: {num_images_per_class * 2}")

if __name__ == "__main__":
    print("=" * 50)
    print("Generating Sample Retinal Images")
    print("=" * 50)
    
    # Generate dataset for training
    generate_dataset(num_images_per_class=100, output_dir='dataset')
    
    print("\n" + "=" * 50)
    print("Sample images generated successfully!")
    print("You can now train the model.")
    print("=" * 50)
