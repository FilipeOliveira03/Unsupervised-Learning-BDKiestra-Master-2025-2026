import os

def paths_datasets_vm(path: str):
    if path == "anomaly_validation_ngrowth":
        return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/no_growth'
    elif path == "anomaly_validation_zgrowth":
        return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'
    elif path == "anomaly_test_ngrowth":
        return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/no_growth'
    elif path == "anomaly_test_zgrowth":
        return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/zgrowth'
    elif path == "only_growth":
        return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/growth_no-growth_set/growth'
    elif path == "raw_data":
        return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Raw/converted_raw'
    else:
        return 'Path not recognized'

def paths_models_weights_dowmloaded(name_model: str):
    if name_model == "simclr_res18_stl10":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet18_100-epochs_stl10/checkpoint_0100.pth.tar'
    elif name_model == "simclr_res18_cifar10":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet18_100-epochs_cifar10/checkpoint_0100.pth.tar'
    elif name_model == "simclr_res50_stl10":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet50_50-epochs_stl10/checkpoint_0040.pth.tar'
    else:
        return 'Path not recognized'

def paths_models_trained_vm(name_model: str):
    if name_model == "simclr_res18_stl10_trained_raw":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_raw/simclr_res18_stl10_model.pth'
    elif name_model == "simclr_res18_cifar10_trained_raw":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_raw/simclr_res18_cifar10_model.pth'
    elif name_model == "simclr_res50_stl10_trained_raw":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_raw/simclr_res50_stl10_model.pth'
    elif name_model == "simclr_res18_stl10_trained_validation_growth":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_validation_growth/simclr_res18_stl10_model.pth'
    elif name_model == "simclr_res18_cifar10_raw_data_trained_validation_growth":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_validation_growth/simclr_res18_cifar10_model.pth'
    elif name_model == "simclr_res50_stl10_raw_data_trained_validation_growth":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_validation_growth/simclr_res50_stl10_model.pth'
    else:
        return 'Name not recognized'


def paths_features_vm(name_features: str):
    if name_features == "simclr_res18_stl10":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/feat_simclr_res18_stl10.npz'
    elif name_features == "simclr_res18_cifar10":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/feat_simclr_res18_cifar10.npz'
    elif name_features == "simclr_res50_stl10":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/feat_simclr_res50_stl10.npz'
    elif name_features == "normal_resnet18":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/feat_normal_res18.npz'
    elif name_features == "normal_resnet50":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/feat_normal_res50.npz'
    elif name_features == "dino":
        return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/feat_dino.npz'
    else:
        return 'Path not recognized'

def concat_path (path: str, name: str):
    return f"{path}/{name}"