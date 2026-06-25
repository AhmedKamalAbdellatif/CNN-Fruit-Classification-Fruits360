# ======================================
# Task 3 - Data Augmentation Experiment
# ======================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Rescaling, Dropout, RandomFlip,
    RandomRotation, RandomZoom,
    RandomContrast, GaussianNoise
)

from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, precision_score, recall_score


# ======================================
# Reading Folders
# ======================================

train_dir = "data/fruits360/fruits-360_100x100/fruits-360/Training"
test_dir = "data/fruits360/fruits-360_100x100/fruits-360/Test"

img_size = (100, 100)
batch_size = 32


train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="training",
    seed=42,
    label_mode="categorical",
    image_size=img_size,
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="validation",
    seed=42,
    label_mode="categorical",
    image_size=img_size,
    batch_size=batch_size
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="categorical"
)

class_names = train_ds.class_names
num_of_classes = len(class_names)


# ======================================
# Data Augmentation
# ======================================

data_augmentation = Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.1),
    RandomZoom(0.1),
    RandomContrast(0.2),
])


# ======================================
# Show Augmented Images
# ======================================

plt.figure(figsize=(10, 10))

for images, labels in train_ds.take(1):
    augmented_images = data_augmentation(images)

    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(augmented_images[i].numpy().astype("uint8"))
        plt.axis("off")

plt.suptitle("Examples of Augmented Training Images")
plt.show()


# ======================================
# Build Model With Augmentation
# ======================================

model_aug = Sequential([
    data_augmentation,

    Rescaling(1./255, input_shape=(100, 100, 3)),

    GaussianNoise(0.05),

    Conv2D(32, (3, 3), strides=(1, 1), padding="same", activation="relu"),
    MaxPooling2D(),

    Conv2D(64, (3, 3), strides=(1, 1), padding="same", activation="relu"),
    MaxPooling2D(),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(num_of_classes, activation="softmax")
])


# ======================================
# Compile Model
# ======================================

learning_rate = 0.001

model_aug.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ======================================
# Early Stopping
# ======================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)


# ======================================
# Train Model
# ======================================

Epochs = 30

history_aug = model_aug.fit(
    train_ds,
    epochs=Epochs,
    validation_data=val_ds,
    callbacks=[early_stop],
    verbose=1
)


# ======================================
# Save Model
# ======================================
'''
model_aug.save("fruit_cnn_model_augmented.keras")

print("Augmented model saved successfully")
'''

# ======================================
# Evaluate Model
# ======================================

test_loss, test_acc = model_aug.evaluate(test_ds)

y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model_aug.predict(images, verbose=0)

    true_classes = np.argmax(labels.numpy(), axis=1)
    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(true_classes)
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

macro_precision = precision_score(y_true, y_pred, average="macro")
macro_recall = recall_score(y_true, y_pred, average="macro")

print("\n===== FINAL RESULTS WITH AUGMENTATION =====")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Train Accuracy: {history_aug.history['accuracy'][-1]:.4f}")
print(f"Validation Accuracy: {history_aug.history['val_accuracy'][-1]:.4f}")
print(f"Train Loss: {history_aug.history['loss'][-1]:.4f}")
print(f"Validation Loss: {history_aug.history['val_loss'][-1]:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)


# ======================================
# Accuracy Curves
# ======================================

plt.plot(history_aug.history["accuracy"], label="Train Accuracy")
plt.plot(history_aug.history["val_accuracy"], label="Validation Accuracy")
plt.title("Accuracy With Data Augmentation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()


# ======================================
# Loss Curves
# ======================================

plt.plot(history_aug.history["loss"], label="Train Loss")
plt.plot(history_aug.history["val_loss"], label="Validation Loss")
plt.title("Loss With Data Augmentation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()