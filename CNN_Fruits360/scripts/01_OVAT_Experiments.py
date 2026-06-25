#imports
import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Rescaling
from tensorflow.keras.callbacks import EarlyStopping
#from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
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

    Conv2D(16, (3, 3), strides=(1,1), padding='valid',activation='relu'), #each convolution generates feature map.
    MaxPooling2D(),

    Conv2D(32, (3, 3),strides=(1,1), padding='valid',activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dense(128,activation='relu'),
    #Dense(num_of_classes,activation='sigmoid')
    Dense(num_of_classes,activation='softmax')
])
learning_rate=0.001
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),loss='categorical_crossentropy',metrics=['accuracy'])
Epochs=10
history=model.fit(train_ds,epochs=Epochs,batch_size=batch_size,verbose=1,validation_data=val_ds)
test_loss,test_acc=model.evaluate(test_ds)
print(f"test_loss: {test_loss :.4f},test_acc: {test_acc :.4f}")

print("\n===== FINAL RESULTS =====")

print(f"Train Accuracy : {history.history['accuracy'][-1]:.4f}")

print(f"Validation Accuracy : {history.history['val_accuracy'][-1]:.4f}")

print(f"Train Loss : {history.history['loss'][-1]:.4f}")

print(f"Validation Loss : {history.history['val_loss'][-1]:.4f}")

print("=========================")
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.show()