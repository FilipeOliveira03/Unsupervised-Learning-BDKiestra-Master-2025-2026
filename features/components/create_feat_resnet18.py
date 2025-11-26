import torch

from features.elements.resnet18.extract_features_resnet18 import extract_features_resnet
from features.elements.resnet18.load_resnet18 import load_model_resnet
from features.elements.save_features import save_features


def process_get_features_resnet18(dataset, path_save_features, use_resnet50: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet_model = load_model_resnet(device, use_resnet50)

    image_names, features_extracted = extract_features_resnet(dataset, device, resnet_model)

    save_features(image_names, features_extracted, path_save_features)
