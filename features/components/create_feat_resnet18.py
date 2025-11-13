import torch

from features.elements.resnet18.extract_features_resnet18 import extract_features
from features.elements.resnet18.load_resnet18 import load_model_resnet18
from features.elements.save_features import save_features


def process_get_features_resnet18(dataset, path_save_features):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet18_model = load_model_resnet18(device)

    image_names, features_extracted = extract_features(dataset, device, resnet18_model)

    save_features(image_names, features_extracted, path_save_features)
