import torch

from data.elements.load_data import get_data_dataloader_aug
from features.elements.simclr.load_simclr import load_model_simclr
from features.elements.simclr.train_simclr import training_simclr
from other_utils.elements.paths_vm import paths_datasets_vm, paths_models_weights_dowmloaded

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

images_path_val_ngrowth = paths_datasets_vm('anomaly_validation_ngrowth')
images_path_val_zgrowth = paths_datasets_vm('anomaly_validation_zgrowth')
images_path_growth = paths_datasets_vm('only_growth')
images_raw_data = paths_datasets_vm('raw_data')

def training (path_weight:str, model_name:str, use_resnet50: bool):

    dataset = [
        get_data_dataloader_aug(images_path_val_ngrowth),
        get_data_dataloader_aug(images_path_val_zgrowth),
        get_data_dataloader_aug(images_path_growth),
        # get_data_dataloader_aug(images_raw_data),
    ]

    simclr_model = load_model_simclr(device, use_resnet50=use_resnet50)

    checkpoint = torch.load(path_weight, map_location='cpu')

    # O dicionário de pesos está dentro de "state_dict"
    state_dict = checkpoint['state_dict']

    # Alguns checkpoints guardam chaves com prefixo "module." (de DataParallel)
    # Vamos removê-los para garantir compatibilidade
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    # Agora carrega os pesos
    simclr_model.load_state_dict(new_state_dict, strict=False)

    # print(simclr_model)

    training_simclr(dataset, simclr_model, device, model_name)

if __name__ == '__main__':
    path_weight_res18_stl10 = paths_models_weights_dowmloaded('simclr_res18_stl10')
    path_weight_res18_cifar10 = paths_models_weights_dowmloaded('simclr_res18_cifar10')
    path_weight_res50_stl10 = paths_models_weights_dowmloaded('simclr_res50_stl10')

    model_name_res18_stl10 = 'simclr_res18_stl10_model.pth'
    model_name_res18_cifar10 = 'simclr_res18_cifar10_model.pth'
    model_name_res50_stl10 = 'simclr_res50_stl10_model.pth'

    training(path_weight_res18_stl10, model_name_res18_stl10, False)
    training(path_weight_res18_cifar10, model_name_res18_cifar10, False)
    training(path_weight_res50_stl10, model_name_res50_stl10, True)