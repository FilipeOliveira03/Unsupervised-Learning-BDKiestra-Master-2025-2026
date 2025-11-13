import torch


from features.elements.save_features import save_features
from features.elements.simclr.extract_features_simclr import extract_features_simclr


def process_get_features_simclr(dataset_features, simclr_model, device, path_save_features):

    image_names, features_extracted = extract_features_simclr(dataset_features, device, simclr_model)

    save_features(image_names, features_extracted, path_save_features)
