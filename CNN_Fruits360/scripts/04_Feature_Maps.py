import tensorflow as tf
import matplotlib.pyplot as plt

# ======================================
# Load trained model
# ======================================

model = tf.keras.models.load_model(
    "fruit_cnn_model.keras"
)

print("Model loaded successfully")

# ======================================
# Select convolution layer
# ======================================

conv_layer_name = "conv2d_1"
# Can be modified based on name of desired Layer

feature_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=model.get_layer(conv_layer_name).output
)

# ======================================
# Select ONE fixed image
# ======================================

image_path = (
    "data/fruits360/fruits-360_100x100/"
    "fruits-360/Test/Banana 1/86_100.jpg"
)

sample_image = tf.keras.utils.load_img(
    image_path,
    target_size=(100, 100)
)

sample_image = tf.keras.utils.img_to_array(
    sample_image
)

# ======================================
# Show original image
# ======================================

plt.figure(figsize=(4,4))

plt.imshow(
    sample_image.astype("uint8")
)

plt.title("Original Image")

plt.axis("off")

plt.show()

# ======================================
# Generate feature maps
# ======================================

img_batch = tf.expand_dims(
    sample_image,
    axis=0
)

feature_maps = feature_model.predict(
    img_batch
)

print(
    "Feature maps shape:",
    feature_maps.shape
)


plt.figure(figsize=(12,8))

plt.suptitle(
    f"Feature Maps - {conv_layer_name}",
    fontsize=16
)

for i in range(16):

    plt.subplot(4,4,i + 1)
    plt.imshow(feature_maps[0,:,:,i],cmap="gray")
    plt.axis("off")
    plt.title(f"Filter {i+1}")
plt.tight_layout()
plt.show()


# ======================================
# Show feature maps
# ======================================
