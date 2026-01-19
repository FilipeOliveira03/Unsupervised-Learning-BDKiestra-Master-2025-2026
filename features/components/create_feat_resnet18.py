import torch

from features.elements.resnet18.extract_features_resnet_18 import extract_features_resnet
from features.elements.resnet18.load_resnet18 import load_model_resnet
from features.elements.save_features import save_features


def process_get_features_resnet18(dataset_val, dataset_test, path_save_features_val, path_save_features_test, use_resnet50: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet_model = load_model_resnet(device, use_resnet50)

    image_names_val, features_extracted_val = extract_features_resnet(dataset_val, device, resnet_model)

    save_features(image_names_val, features_extracted_val, path_save_features_val)

    image_names_test, features_extracted_test = extract_features_resnet(dataset_test, device, resnet_model)

    save_features(image_names_test, features_extracted_test, path_save_features_test)
