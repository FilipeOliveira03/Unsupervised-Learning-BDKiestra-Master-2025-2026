import torch

from data.elements.load_data import get_data_dataloader
from features.components.create_feat_dino import process_get_features_dino
from features.components.create_feat_resnet18 import process_get_features_resnet18
from features.components.create_feat_simclr import process_get_features_simclr
from features.elements.resnet18.load_resnet18 import load_model_resnet
from features.elements.simclr.load_simclr import load_model_simclr
from other_utils.elements.paths_vm import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

images_path_test_ngrowth = paths_datasets_vm('anomaly_test_ngrowth')
images_path_test_zgrowth = paths_datasets_vm('anomaly_test_zgrowth')

def feature_extraction_downloaded_weights(use_resnet50: bool, path_model: str, path_save_features: str):
    dataset = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    simclr_model = load_model_simclr(device, use_resnet50=use_resnet50)

    checkpoint = torch.load(path_model, map_location='cpu')

    # O dicionário de pesos está dentro de "state_dict"
    state_dict = checkpoint['state_dict']

    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    simclr_model.load_state_dict(new_state_dict, strict=False)

    process_get_features_simclr(dataset, simclr_model, device,
                                path_save_features)

def feature_extraction_own_models(use_resnet50: bool, path_model: str, path_save_features: str):
    dataset = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    simclr_model = load_model_simclr(device, use_resnet50=use_resnet50)

    state_dict = torch.load(path_model, map_location=torch.device('cuda'))
    simclr_model.load_state_dict(state_dict)

    process_get_features_simclr(dataset, simclr_model, device,
                                path_save_features)

def feature_extraction_resnet(use_resnet50: bool, path_save_features: str):
    dataset = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    process_get_features_resnet18(dataset, path_save_features, use_resnet50)

def feature_extraction_dino(model_name: str, path_save_features: str):
    dataset = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    process_get_features_dino(dataset, path_save_features, model_name, is_resnet=True)

if __name__ == '__main__':
    # path_model = paths_models_trained_vm('simclr_res18_stl10_trained_validation_growth')
    # path_save_features = paths_features_vm('simclr_res18_stl10')
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model, path_save_features=path_save_features)

    # path_model = paths_models_trained_vm('simclr_res18_cifar10_raw_data_trained_validation_growth')
    # path_save_features = paths_features_vm('simclr_res18_cifar10')
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model, path_save_features=path_save_features)
    #
    # path_model = paths_models_trained_vm('simclr_res50_stl10_raw_data_trained_validation_growth')
    # path_save_features = paths_features_vm('simclr_res50_stl10')
    # feature_extraction_own_models(use_resnet50=True, path_model=path_model, path_save_features=path_save_features)

    # path_save_features = paths_features_vm('normal_resnet50')
    # feature_extraction_resnet(use_resnet50=True, path_save_features=path_save_features)

    path_save_features = paths_features_vm('dino')
    model_name = 'dino_vits16'

    '''
    Dino V1
    - 'dino_vits16' (Default: Fast, Good balance)
    - 'dino_vits8'  (Best for small details/textures)
    - 'dino_vitb16' (Larger model, more capacity)
    - 'dino_resnet50' (Standard ResNet architecture)
    
    Dino V2
    - 'dinov2_vits14'
    - 'dinov2_vitb14'
    - 'dinov2_vitl14'
    - 'dinov2_vitg14'
    '''
    feature_extraction_dino(path_save_features=path_save_features, model_name=model_name)
