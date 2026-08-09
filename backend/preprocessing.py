import cv2
import os
import numpy as np

DATASET_PATH = "backend/dataset"  # Make sure you have male/ and female/ folders here
IMG_SIZE = 224

def preprocess_image(image_path):
    """Preprocess fingerprint from file path"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")

    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    enhanced = cv2.equalizeHist(blurred)

    return enhanced

def preprocess_image_from_array(img):
    """Preprocess fingerprint from numpy array (Flask upload)"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    enhanced = cv2.equalizeHist(blurred)

    return enhanced

def augment_image(img):
    """Return a list of augmented versions of the image"""
    images = [img]
    images.append(cv2.flip(img, 1))  # Horizontal flip
    images.append(cv2.flip(img, 0))  # Vertical flip

    rows, cols = img.shape
    for angle in [-10, 10]:
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
        rotated = cv2.warpAffine(img, M, (cols, rows))
        images.append(rotated)

    return images

def load_dataset(augment=True):
    """Load all images and labels"""
    images = []
    labels = []

    for label, gender in enumerate(["male", "female"]):
        folder = os.path.join(DATASET_PATH, gender)
        for file in os.listdir(folder):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_path = os.path.join(folder, file)
                img = preprocess_image(img_path)

                if augment:
                    for aug in augment_image(img):
                        images.append(aug)
                        labels.append(label)
                else:
                    images.append(img)
                    labels.append(label)

    return np.array(images), np.array(labels)
