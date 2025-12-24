import torch

from data.elements.load_data import get_data_dataloader
from features.components.create_feat_dino import process_get_features_dino
from features.components.create_feat_resnet18 import process_get_features_resnet18
from features.components.create_feat_simclr import process_get_features_simclr
from features.elements.resnet18.load_resnet18 import load_model_resnet
from features.elements.simclr.load_simclr import load_model_simclr
from other_utils.elements.paths_vm import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

images_path_val_ngrowth = paths_datasets_vm('anomaly_validation_ngrowth')
images_path_val_zgrowth = paths_datasets_vm('anomaly_validation_zgrowth')

images_path_test_ngrowth = paths_datasets_vm('anomaly_test_ngrowth')
images_path_test_zgrowth = paths_datasets_vm('anomaly_test_zgrowth')

def feature_extraction_downloaded_weights(use_resnet50: bool, path_model: str, path_save_features_val: str, path_save_features_test: str):
    dataset_val = [
        get_data_dataloader(images_path_val_ngrowth),
        get_data_dataloader(images_path_val_zgrowth),
    ]

    dataset_test = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    simclr_model = load_model_simclr(device, use_resnet50=use_resnet50)

    checkpoint = torch.load(path_model, map_location='cpu')

    # O dicionário de pesos está dentro de "state_dict"
    state_dict = checkpoint['state_dict']

    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    simclr_model.load_state_dict(new_state_dict, strict=False)

    process_get_features_simclr(simclr_model, device,dataset_val, dataset_test, path_save_features_val, path_save_features_test)

def feature_extraction_own_models(use_resnet50: bool, path_model: str, path_save_features_val: str, path_save_features_test: str):
    dataset_val = [
        get_data_dataloader(images_path_val_ngrowth),
        get_data_dataloader(images_path_val_zgrowth),
    ]

    dataset_test = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    simclr_model = load_model_simclr(device, use_resnet50=use_resnet50)

    state_dict = torch.load(path_model, map_location=torch.device('cuda'))
    simclr_model.load_state_dict(state_dict)

    process_get_features_simclr(simclr_model, device,dataset_val,dataset_test, path_save_features_val, path_save_features_test)

def feature_extraction_resnet(use_resnet50: bool, path_save_features_val: str, path_save_features_test: str):
    dataset_val = [
        get_data_dataloader(images_path_val_ngrowth),
        get_data_dataloader(images_path_val_zgrowth),
    ]

    dataset_test = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    process_get_features_resnet18(dataset_val, dataset_test, path_save_features_val, path_save_features_test, use_resnet50)

def feature_extraction_dino(model_name: str, path_save_features_val: str, path_save_features_test:str):
    dataset_val = [
        get_data_dataloader(images_path_val_ngrowth),
        get_data_dataloader(images_path_val_zgrowth),
    ]

    dataset_test = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    process_get_features_dino(dataset_val, dataset_test, path_save_features_val, path_save_features_test, model_name, is_resnet=True)

if __name__ == '__main__':

    '''
    SIMCLR NO FINETUNE IN HERE 
    '''

    path_model_res18_stl10 = paths_models_weights_dowmloaded('simclr_res18_stl10')
    path_save_features_val = paths_features_vm('simclr_res18_stl10_val', folder='no_finetune')
    path_save_features_test = paths_features_vm('simclr_res18_stl10_test', folder='no_finetune')

    feature_extraction_downloaded_weights(use_resnet50=False,path_model=path_model_res18_stl10 ,path_save_features_val=path_save_features_val,path_save_features_test=path_save_features_test)

    path_model_res18_cifar10 = paths_models_weights_dowmloaded('simclr_res18_cifar10')
    path_save_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='no_finetune')
    path_save_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='no_finetune')

    feature_extraction_downloaded_weights(use_resnet50=False,path_model=path_model_res18_cifar10 ,path_save_features_val=path_save_features_val,path_save_features_test=path_save_features_test)

    path_model_res50_stl10 = paths_models_weights_dowmloaded('simclr_res50_stl10')
    path_save_features_val = paths_features_vm('simclr_res50_stl10_val', folder='no_finetune')
    path_save_features_test = paths_features_vm('simclr_res50_stl10_test', folder='no_finetune')

    feature_extraction_downloaded_weights(use_resnet50=True,path_model=path_model_res50_stl10 ,path_save_features_val=path_save_features_val,path_save_features_test=path_save_features_test)

    '''
    SIMCLR FINETUNE SMALL DATA IN HERE 
    '''

    # path_model_res18_stl10 = paths_models_trained_vm('simclr_res18_stl10_trained_validation_growth')
    # path_save_features_val = paths_features_vm('simclr_res18_stl10_val', folder='finetune_small_data')
    # path_save_features_test = paths_features_vm('simclr_res18_stl10_test', folder='finetune_small_data')
    #
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model_res18_stl10,
    #                                       path_save_features_val=path_save_features_val,
    #                                       path_save_features_test=path_save_features_test)

    # path_model_res18_cifar10 = paths_models_trained_vm('simclr_res18_cifar10_trained_validation_growth')
    # path_save_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='finetune_small_data')
    # path_save_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='finetune_small_data')
    #
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model_res18_cifar10,
    #                                       path_save_features_val=path_save_features_val,
    #                                       path_save_features_test=path_save_features_test)
    #
    # path_model_res50_stl10 = paths_models_trained_vm('simclr_res50_stl10_trained_validation_growth')
    # path_save_features_val = paths_features_vm('simclr_res50_stl10_val', folder='finetune_small_data')
    # path_save_features_test = paths_features_vm('simclr_res50_stl10_test', folder='finetune_small_data')
    #
    # feature_extraction_own_models(use_resnet50=True, path_model=path_model_res50_stl10,
    #                                       path_save_features_val=path_save_features_val,
    #                                       path_save_features_test=path_save_features_test)

    '''
    SIMCLR FINETUNE LARGE DATA IN HERE 
    '''

    # path_model_res18_stl10 = paths_models_trained_vm('simclr_res18_stl10_trained_raw')
    # path_save_features_val = paths_features_vm('simclr_res18_stl10_val', folder='finetune_large_data')
    # path_save_features_test = paths_features_vm('simclr_res18_stl10_test', folder='finetune_large_data')
    #
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model_res18_stl10,
    #                               path_save_features_val=path_save_features_val,
    #                               path_save_features_test=path_save_features_test)
    #
    # path_model_res18_cifar10 = paths_models_trained_vm('simclr_res18_cifar10_trained_raw')
    # path_save_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='finetune_large_data')
    # path_save_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='finetune_large_data')
    #
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model_res18_cifar10,
    #                               path_save_features_val=path_save_features_val,
    #                               path_save_features_test=path_save_features_test)
    #
    # path_model_res50_stl10 = paths_models_trained_vm('simclr_res50_stl10_trained_raw')
    # path_save_features_val = paths_features_vm('simclr_res50_stl10_val', folder='finetune_large_data')
    # path_save_features_test = paths_features_vm('simclr_res50_stl10_test', folder='finetune_large_data')
    #
    # feature_extraction_own_models(use_resnet50=True, path_model=path_model_res50_stl10,
    #                               path_save_features_val=path_save_features_val,
    #                               path_save_features_test=path_save_features_test)




    '''
    RESNET ONLY IN HERE
    '''

    # path_save_features_val_rn18 = paths_features_vm('normal_resnet18_val')
    # path_save_features_test_rn18 = paths_features_vm('normal_resnet18_test')
    # feature_extraction_resnet(use_resnet50=False, path_save_features_val=path_save_features_val_rn18, path_save_features_test= path_save_features_test_rn18)
    #
    # path_save_features_val_rn50 = paths_features_vm('normal_resnet50_val')
    # path_save_features_test_rn50 = paths_features_vm('normal_resnet50_test')
    # feature_extraction_resnet(use_resnet50=True,  path_save_features_val=path_save_features_val_rn50, path_save_features_test= path_save_features_test_rn50)

    '''
    DINO IN HERE
    '''
    # model_names = [
    #     'dino_vits16',
    #     'dino_vits8',
    #     'dino_vitb16',
    #     'dino_resnet50',
    #     'dinov2_vits14',
    #     'dinov2_vitb14',
    #     'dinov2_vitl14',
    #     'dinov2_vitg14',
    # ]
    #
    # for model_name in model_names:
    #     path_save_features_val = paths_features_vm('dino_val', model_name=model_name)
    #     path_save_features_test = paths_features_vm('dino_test', model_name=model_name)
    #
    #     feature_extraction_dino(path_save_features_val=path_save_features_val,
    #                             path_save_features_test=path_save_features_test, model_name=model_name)


    '''
    OTHER
    '''

    # path_model = paths_models_trained_vm('simclr_res18_stl10_trained_raw')
    # path_save_features = paths_features_vm('simclr_res18_stl10')
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model, path_save_features=path_save_features)
    #
    # path_model = paths_models_trained_vm('simclr_res18_cifar10_trained_raw')
    # path_save_features = paths_features_vm('simclr_res18_cifar10')
    # feature_extraction_own_models(use_resnet50=False, path_model=path_model, path_save_features=path_save_features)
    #
    # path_model = paths_models_trained_vm('simclr_res50_stl10_trained_raw')
    # path_save_features = paths_features_vm('simclr_res50_stl10')
    # feature_extraction_own_models(use_resnet50=True, path_model=path_model, path_save_features=path_save_features)
