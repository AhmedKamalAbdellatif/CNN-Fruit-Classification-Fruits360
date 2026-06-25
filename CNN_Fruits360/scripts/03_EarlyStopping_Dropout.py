#imports
import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Rescaling,  Dropout, AveragePooling2D, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping
#from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, precision_score, recall_score
import numpy as np
#Reading Folders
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
    label_mode="categorical",
    seed=42,
    image_size=(100,100),
    batch_size=32
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="categorical"
)
class_names=train_ds.class_names
num_of_classes=len(class_names)
model=Sequential([
    Rescaling(1./255, input_shape=(100, 100, 3)),

    Conv2D(32, (3, 3), strides=(1,1), padding='same',activation='relu'), #each convolution generates feature map.
    MaxPooling2D(),

    Conv2D(64, (3, 3),strides=(1,1), padding='same',activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dense(128,activation='relu'),
    Dropout(0.3),
    Dense(num_of_classes,activation='softmax')
])

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True
)
learning_rate=0.001
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),loss='categorical_crossentropy',metrics=['accuracy'])
Epochs=30
history=model.fit(train_ds,epochs=Epochs,batch_size=batch_size,verbose=1,validation_data=val_ds,callbacks=[early_stop])
# Save trained model
model.save("fruit_cnn_model.keras")
print("Model saved successfully")
print("=========================")
test_loss,test_acc=model.evaluate(test_ds)
# =========================
# Precision and Recall
# =========================

y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)

    true_classes = np.argmax(labels.numpy(), axis=1)
    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(true_classes)
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

macro_precision = precision_score(y_true, y_pred, average='macro')
macro_recall = recall_score(y_true, y_pred, average='macro')

print(f"test_loss: {test_loss :.4f},test_acc: {test_acc :.4f}")

print("\n===== FINAL RESULTS =====")

print(f"Train Accuracy : {history.history['accuracy'][-1]:.4f}")

print(f"Validation Accuracy : {history.history['val_accuracy'][-1]:.4f}")

print(f"Train Loss : {history.history['loss'][-1]:.4f}")

print(f"Validation Loss : {history.history['val_loss'][-1]:.4f}")

print("=========================")

print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
))

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.show()