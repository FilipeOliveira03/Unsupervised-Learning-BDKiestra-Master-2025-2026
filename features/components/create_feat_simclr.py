import torch


from features.elements.save_features import save_features
from features.elements.simclr.extract_features_simclr import extract_features_simclr


def process_get_features_simclr(simclr_model, device,dataset_val, dataset_test, path_save_features_val, path_save_features_test):

    image_names_val, features_extracted_val = extract_features_simclr(dataset_val, device, simclr_model)

    save_features(image_names_val, features_extracted_val, path_save_features_val)

    image_names_test, features_extracted_test = extract_features_simclr(dataset_test, device, simclr_model)

    save_features(image_names_test, features_extracted_test, path_save_features_test)
