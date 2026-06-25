import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# ======================================
# Load trained model
# ======================================

model = tf.keras.models.load_model(
    "fruit_cnn_model.keras"
)

# ======================================
# Load test dataset
# ======================================

test_dir = "data/fruits360/fruits-360_100x100/fruits-360/Test"

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(100,100),
    batch_size=32,
    label_mode="categorical",
    shuffle=False
)

class_names = test_ds.class_names

# ======================================
# Predict all test images
# ======================================

all_images = []
all_true = []
all_pred = []
all_conf = []

for images, labels in test_ds:

    preds = model.predict(images)

    true_idx = np.argmax(
        labels.numpy(),
        axis=1
    )

    pred_idx = np.argmax(
        preds,
        axis=1
    )

    confidence = np.max(
        preds,
        axis=1
    )

    all_images.append(
        images.numpy()
    )

    all_true.extend(
        true_idx
    )

    all_pred.extend(
        pred_idx
    )

    all_conf.extend(
        confidence
    )

all_images = np.concatenate(
    all_images,
    axis=0
)

all_true = np.array(
    all_true
)

all_pred = np.array(
    all_pred
)

all_conf = np.array(
    all_conf
)

correct = (
    all_true == all_pred
)

# ======================================
# Select BEST predictions
# Correct + high confidence
# Different classes
# ======================================

correct_indices = np.where(
    correct
)[0]

sorted_correct = correct_indices[
    np.argsort(
        all_conf[
            correct_indices
        ]
    )[::-1]
]

best_indices = []

used_classes = set()

for idx in sorted_correct:

    cls = all_true[idx]

    if cls not in used_classes:

        best_indices.append(
            idx
        )

        used_classes.add(
            cls
        )

    if len(best_indices) == 3:
        break

best_indices = np.array(
    best_indices
)

# ======================================
# Select WORST predictions
# Wrong + high confidence
# Different classes
# ======================================

wrong_indices = np.where(
    ~correct
)[0]

sorted_wrong = wrong_indices[
    np.argsort(
        all_conf[
            wrong_indices
        ]
    )[::-1]
]

worst_indices = []

used_classes = set()

for idx in sorted_wrong:

    cls = all_true[idx]

    if cls not in used_classes:

        worst_indices.append(
            idx
        )

        used_classes.add(
            cls
        )

    if len(worst_indices) == 3:
        break

worst_indices = np.array(
    worst_indices
)

# ======================================
# Visualization Function
# ======================================

def show_examples(
    indices,
    title
):

    plt.figure(
        figsize=(12,4)
    )

    plt.suptitle(
        title,
        fontsize=16
    )

    for i, idx in enumerate(indices):

        plt.subplot(
            1,
            3,
            i+1
        )

        plt.imshow(
            all_images[idx].astype(
                "uint8"
            )
        )

        plt.axis(
            "off"
        )

        true_label = class_names[
            all_true[idx]
        ]

        pred_label = class_names[
            all_pred[idx]
        ]

        confidence = all_conf[idx]

        plt.title(

            f"True: {true_label}\n"

            f"Pred: {pred_label}\n"

            f"Conf: {confidence:.4f}"

        )

    plt.tight_layout()

    plt.show()

# ======================================
# Show Results
# ======================================

show_examples(
    best_indices,
    "3 Best Predictions"
)

show_examples(
    worst_indices,
    "3 Worst Predictions"
)