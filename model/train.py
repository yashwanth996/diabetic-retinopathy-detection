#!/usr/bin/env python3
"""
Training pipeline for binary diabetic retinopathy screening.
Production-grade model with EfficientNet backbone and advanced augmentation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS_HEAD = 10
EPOCHS_FINE_TUNE = 15
LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-4

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(r"C:\Users\Yash\Downloads\extracted_archive\colored_images")
# For real dataset: download https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-balanced (~50MB)
# Extract to model/diabetic-retinopathy-balanced/gaussian_filtered_images/gaussian_filtered_images/
# Then uncomment below to use real data
# DATA_DIR = MODEL_DIR / "diabetic-retinopathy-balanced" / "gaussian_filtered_images" / "gaussian_filtered_images"
BACKEND_MODEL_PATH = MODEL_DIR.parent / "backend" / "dr_retina_classifier.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"
REPORT_PATH = MODEL_DIR / "evaluation_report.json"

AUTOTUNE = tf.data.AUTOTUNE
tf.keras.utils.set_random_seed(SEED)


def list_samples() -> tuple[list[str], list[int]]:
    filepaths: list[str] = []
    labels: list[int] = []
    for class_name, label in (("0", 0), ("1", 1), ("2", 1), ("3", 1), ("4", 1)):
        class_dir = DATA_DIR / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing required directory: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            filepaths.append(str(path))
            labels.append(label)
    if not filepaths:
        raise RuntimeError("No training images were found in model/dataset.")
    return filepaths, labels


def extract_retinal_region(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        if min(w, h) >= 64:
            image = image[y : y + h, x : x + w]
    return image


def load_and_prepare_image(path_bytes: bytes) -> np.ndarray:
    path = path_bytes.decode("utf-8")
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to load image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = extract_retinal_region(image)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    image = image.astype("float32") / 255.0
    return image


def tf_load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.numpy_function(load_and_prepare_image, [path], tf.float32)
    image.set_shape((IMG_SIZE, IMG_SIZE, 3))
    label = tf.cast(label, tf.float32)
    return image, label


def build_dataset(paths: Iterable[str], labels: Iterable[int], training: bool) -> tf.data.Dataset:
    path_list = list(paths)
    label_list = list(labels)
    ds = tf.data.Dataset.from_tensor_slices((path_list, label_list))
    if training:
        ds = ds.shuffle(buffer_size=len(path_list), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(tf_load_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


def build_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build VGG16-based model with advanced augmentation for retinal images"""
    try:
        base_model = VGG16(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
        print("Loaded VGG16 ImageNet weights.")
    except Exception:
        base_model = VGG16(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
        print("ImageNet weights unavailable. Training VGG16 from scratch.")
    base_model.trainable = False

    # Advanced augmentation for retinal images
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomFlip("vertical", trainable=False),  # Sometimes flip vertically for fundus
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
            layers.RandomBrightness(0.1),
            layers.GaussianNoise(0.02),
        ],
        name="augmentation",
    )

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="retina_dr_classifier_vgg16")
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.SpecificityAtSensitivity(0.5, name="specificity"),
        ],
    )
    return model, base_model


def make_callbacks(stage_name: str) -> list[tf.keras.callbacks.Callback]:
    checkpoint_name = MODEL_DIR / f"best_{stage_name}.keras"
    return [
        ModelCheckpoint(filepath=str(checkpoint_name), monitor="val_auc", mode="max", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        CSVLogger(str(MODEL_DIR / f"training_{stage_name}.log")),
    ]


def merge_histories(*histories: tf.keras.callbacks.History) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(float(v) for v in values)
    return merged


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def evaluate_model(model: tf.keras.Model, validation_ds: tf.data.Dataset, y_true: np.ndarray) -> None:
    probabilities = model.predict(validation_ds, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, predictions)
    report = classification_report(y_true, predictions, target_names=["No DR", "DR"], output_dict=True)
    auc = float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0

    evaluation_payload = {
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "roc_auc": auc,
    }
    save_json(REPORT_PATH, evaluation_payload)

    print("\nValidation confusion matrix:")
    print(matrix)
    print(f"Validation ROC AUC: {auc:.4f}")


def main() -> None:
    filepaths, labels = list_samples()
    labels_array = np.array(labels)

    if len(filepaths) < 20:
        raise RuntimeError("Dataset is too small. Use at least 20 labeled retinal images to train.")

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        filepaths,
        labels_array,
        test_size=0.2,
        random_state=SEED,
        stratify=labels_array,
    )

    print(f"Training samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")

    train_ds = build_dataset(train_paths, train_labels, training=True)
    val_ds = build_dataset(val_paths, val_labels, training=False)

    class_weights_raw = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=train_labels)
    class_weights = {0: float(class_weights_raw[0]), 1: float(class_weights_raw[1])}
    print(f"Class weights: {class_weights}")

    model, base_model = build_model()
    model.summary()

    print("\nStage 1: training classifier head")
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        class_weight=class_weights,
        callbacks=make_callbacks("head"),
        verbose=1,
    )

    print("\nStage 2: fine-tuning upper VGG16 blocks")
    base_model.trainable = True
    # Fine-tune from layer 15 onwards
    for layer in base_model.layers[:15]:
        layer.trainable = False
    
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.SpecificityAtSensitivity(0.5, name="specificity"),
        ],
    )

    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE_TUNE,
        class_weight=class_weights,
        callbacks=make_callbacks("fine_tune"),
        verbose=1,
    )

    history = merge_histories(history_head, history_fine)
    save_json(HISTORY_PATH, history)

    print(f"\nSaving final model to {BACKEND_MODEL_PATH}")
    BACKEND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(BACKEND_MODEL_PATH))
    evaluate_model(model, val_ds, np.array(val_labels))
    print("Training complete.")


if __name__ == "__main__":
    main()
