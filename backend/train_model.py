import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ReduceLROnPlateau

# ---------------- Paths ----------------
GENDER_DATASET = "backend/dataset"
IMG_SIZE = 128

os.makedirs("backend/models", exist_ok=True)

print("\n===== Training CNN Gender Model =====")

# ======================================================
#               LOAD DATASET
# ======================================================

images = []
labels = []
male_count = 0
female_count = 0

label_map = {"male": 0, "female": 1}

for label in label_map:
    folder = os.path.join(GENDER_DATASET, label)
    for file in os.listdir(folder):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            path = os.path.join(folder, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # CHANGE 1: CLAHE — better contrast, no extra compute cost
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img = clahe.apply(img)

            img = img / 255.0
            images.append(img)
            labels.append(label_map[label])

            if label == "male":
                male_count += 1
            else:
                female_count += 1

X = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
y = np.array(labels)

print("\nDataset Statistics:")
print("Total Images:", len(X))
print("Male Images:", male_count)
print("Female Images:", female_count)

# ======================================================
#               TRAIN TEST SPLIT
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ======================================================
#               CNN MODEL
# Same structure as original — just 3 changes inside:
#   1. BatchNormalization after each conv (stabilizes training)
#   2. GlobalAveragePooling2D instead of Flatten (reduces overfitting)
#   3. Wider Dense layer (256 instead of 128)
# ======================================================

model = models.Sequential([

    layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                  input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    layers.BatchNormalization(),   # CHANGE 2
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),   # CHANGE 2
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),   # CHANGE 2
    layers.MaxPooling2D((2, 2)),

    layers.GlobalAveragePooling2D(),  # CHANGE 3: replaces Flatten

    layers.Dense(256, activation="relu"),  # CHANGE 4: wider
    layers.Dropout(0.5),

    layers.Dense(1, activation="sigmoid")
])

# CHANGE 5: slightly lower LR for smoother convergence
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================================================
#               TRAIN MODEL — same 15 epochs, same batch size
# ======================================================

callbacks = [
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks
)

# ======================================================
#               EVALUATION
# ======================================================

preds = (model.predict(X_test) > 0.5).astype("int32")

print("\nClassification Report:\n")
print(classification_report(y_test, preds))

loss, acc = model.evaluate(X_test, y_test)
print("\nCNN Test Accuracy:", acc)

# ======================================================
#               SAVE MODEL
# ======================================================

model.save("backend/models/gender_cnn_model.h5")
print("\n✅ CNN model saved: backend/models/gender_cnn_model.h5")