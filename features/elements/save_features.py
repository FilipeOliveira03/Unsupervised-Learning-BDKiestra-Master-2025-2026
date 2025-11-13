import numpy as np
import os

def save_features(image_names, features_extracted, save_path):

    features_extracted_np = np.array(features_extracted)
    image_names_np = np.array(image_names)

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None

    np.savez_compressed(save_path, image_names=image_names_np, features=features_extracted_np)

    print(f"Saved features extracted in {save_path}")