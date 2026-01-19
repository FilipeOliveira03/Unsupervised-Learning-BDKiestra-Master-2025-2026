import numpy as np
import glob
import os

def create_simple_labels(images_paths):

    labels = []

    for images_path in images_paths:
        class_name = os.path.basename(os.path.normpath(images_path))

        if class_name.lower() == "no_growth":
            numeric_label = 0
        elif class_name.lower() == "zgrowth" or class_name.lower() == "growth":
            numeric_label = 1
        else:
            raise ValueError(f"Classe desconhecida: {class_name}")

        images = glob.glob(os.path.join(images_path, "*.AVIF"))

        labels.extend([numeric_label] * len(images))

    return np.array(labels)