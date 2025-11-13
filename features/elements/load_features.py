import numpy as np

def load_features(load_path):

    data = np.load(load_path, allow_pickle=True)

    image_names = data["image_names"]
    features = data["features"]

    print(f"Total imagens carregadas: {len(image_names)}")
    print(f"Total features extraídas: {len(features)}")

    return image_names, features