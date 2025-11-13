import numpy as np


def show_wrong_image_names(labels_images, pred, image_names):
    misclassified_idx = np.where(labels_images != pred)[0]

    print("\nincorrect images:")
    for i in misclassified_idx:
        print(f"{image_names[i]} -> true: {labels_images[i]}, pred: {pred[i]}")