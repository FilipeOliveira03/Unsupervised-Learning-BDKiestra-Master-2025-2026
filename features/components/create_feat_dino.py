import torch

from features.elements.dino.extract_features_dino import extract_features_dino
from features.elements.dino.load_dino import load_model_dino
from features.elements.save_features import save_features


def process_get_features_dino(dataset, path_save_features, model_name, is_resnet=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino_model = load_model_dino(model_name, device, is_resnet=is_resnet)

    image_names, features_extracted = extract_features_dino(dataset, device, dino_model)

    save_features(image_names, features_extracted, path_save_features)