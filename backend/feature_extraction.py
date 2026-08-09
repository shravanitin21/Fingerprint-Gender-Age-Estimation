import cv2
import numpy as np
import os
from skimage.feature import graycomatrix, graycoprops
from backend.preprocessing import preprocess_image

#               GLCM FEATURE EXTRACTION

def extract_glcm_features(image):
    image = image.astype(np.uint8)

    distances = [1, 2, 3]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]

    glcm = graycomatrix(
        image,
        distances=distances,
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True
    )

    features = []

    for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
        features.extend(graycoprops(glcm, prop).flatten())

    # Add statistical features
    features.append(np.mean(image))
    features.append(np.std(image))
    features.append(np.var(image))
    features.append(np.median(image))
    features.append(np.min(image))
    features.append(np.max(image))
    features.append(np.percentile(image, 25))
    features.append(np.percentile(image, 75))
    # Texture energy
    features.append(np.sum(image**2) / image.size)
    return features


# ======================================================
#               DATASET FEATURE EXTRACTION
# ======================================================

def extract_features(dataset_path, augment=False):

    X = []
    y = []

    label_map = {
        "male": 0,
        "female": 1
    }

    for label in label_map:
        folder_path = os.path.join(dataset_path, label)

        if not os.path.exists(folder_path):
            continue

        for img_name in os.listdir(folder_path):

            img_path = os.path.join(folder_path, img_name)

            processed_img = preprocess_image(img_path)

            if processed_img is None:
                continue

            features = extract_glcm_features(processed_img)

            X.append(features)
            y.append(label_map[label])

    return np.array(X), np.array(y)


# ======================================================
#               AGE ESTIMATION (Heuristic)
# ======================================================

def estimate_age_group(image):

    _, binary = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    ridge_pixels = np.sum(binary == 255)
    total_pixels = binary.size

    ridge_density = (ridge_pixels / total_pixels) * 100

    if ridge_density > 45:
        return "0–18"
    elif ridge_density > 38:
        return "19–30"
    elif ridge_density > 30:
        return "31–45"
    else:
        return "46+"