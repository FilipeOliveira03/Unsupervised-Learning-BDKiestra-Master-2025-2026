import os


BASE_DATASETS = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2'
BASE_PROJECT = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe'

DATASET_PATHS = {
    "anomaly_validation_ngrowth": f"{BASE_DATASETS}/Final_Anomaly_Dataset/val/no_growth",
    "anomaly_validation_zgrowth": f"{BASE_DATASETS}/Final_Anomaly_Dataset/val/zgrowth",
    "anomaly_test_ngrowth": f"{BASE_DATASETS}/Final_Anomaly_Dataset/test/no_growth",
    "anomaly_test_zgrowth": f"{BASE_DATASETS}/Final_Anomaly_Dataset/test/zgrowth",
    "only_growth": f"{BASE_DATASETS}/growth_no-growth_set/growth",
    "raw_data": f"{BASE_DATASETS}/Raw/converted_raw",
}

MODELS_PATHS = {
    # Downloaded
    "simclr_res18_stl10": f"{BASE_PROJECT}/models/pretrained_download/resnet18_100-epochs_stl10/checkpoint_0100.pth.tar",
    "simclr_res18_cifar10": f"{BASE_PROJECT}/models/pretrained_download/resnet18_100-epochs_cifar10/checkpoint_0100.pth.tar",
    "simclr_res50_stl10": f"{BASE_PROJECT}/models/pretrained_download/resnet50_50-epochs_stl10/checkpoint_0040.pth.tar",

    # Trained
    "simclr_res18_stl10_trained_raw": f"{BASE_PROJECT}/models/trained_raw/simclr_res18_stl10_model.pth",
    "simclr_res18_cifar10_trained_raw": f"{BASE_PROJECT}/models/trained_raw/simclr_res18_cifar10_model.pth",
    "simclr_res50_stl10_trained_raw": f"{BASE_PROJECT}/models/trained_raw/simclr_res50_stl10_model.pth",
    "simclr_res18_stl10_trained_validation_growth": f"{BASE_PROJECT}/models/trained_validation_growth/simclr_res18_stl10_model.pth",
    "simclr_res18_cifar10_trained_validation_growth": f"{BASE_PROJECT}/models/trained_validation_growth/simclr_res18_cifar10_model.pth",
    "simclr_res50_stl10_trained_validation_growth": f"{BASE_PROJECT}/models/trained_validation_growth/simclr_res50_stl10_model.pth",
}


# --- 4. Funções de Acesso (Retornam Strings) ---

def paths_datasets_vm(path: str) -> str:
    if path not in DATASET_PATHS:
        raise ValueError(f"Dataset path key '{path}' not recognized.")
    return DATASET_PATHS[path]


def paths_models_weights_dowmloaded(name_model: str) -> str:
    if name_model not in MODELS_PATHS:
        return 'Path not recognized'
    return MODELS_PATHS[name_model]


def paths_models_trained_vm(name_model: str) -> str:
    if name_model not in MODELS_PATHS:
        return 'Name not recognized'
    return MODELS_PATHS[name_model]


def paths_features_vm(name_features: str, model_name: str = None, folder: str = None) -> str:
    feat_base = f"{BASE_PROJECT}/features_extracted"

    if "dino" in name_features:
        if not model_name:
            raise ValueError("model_name is required for DINO features")
        split = "val" if "val" in name_features else "test"
        return f"{feat_base}/dino/feat_{model_name}_{split}.npz"

    if "normal_resnet" in name_features:
        clean_name = name_features.replace('normal_resnet', 'normal_res')
        return f"{feat_base}/resnet/feat_{clean_name}.npz"

    if "simclr" in name_features:
        if not folder:
            raise ValueError("folder is required for SimCLR features")
        return f"{feat_base}/simclr/{folder}/feat_{name_features}.npz"

    return 'Path not recognized'


def concat_path(path: str, name: str) -> str:
    return os.path.join(path, name)

# IN CASE THERE IS SOMETHING WRONG, THIS CODE WORKS WELL AS WELL
#
# def paths_datasets_vm(path: str):
#     if path == "anomaly_validation_ngrowth":
#         return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/no_growth'
#     elif path == "anomaly_validation_zgrowth":
#         return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'
#     elif path == "anomaly_test_ngrowth":
#         return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/no_growth'
#     elif path == "anomaly_test_zgrowth":
#         return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/zgrowth'
#     elif path == "only_growth":
#         return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/growth_no-growth_set/growth'
#     elif path == "raw_data":
#         return '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Raw/converted_raw'
#     else:
#         return 'Path not recognized'
#
# def paths_models_weights_dowmloaded(name_model: str):
#     if name_model == "simclr_res18_stl10":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet18_100-epochs_stl10/checkpoint_0100.pth.tar'
#     elif name_model == "simclr_res18_cifar10":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet18_100-epochs_cifar10/checkpoint_0100.pth.tar'
#     elif name_model == "simclr_res50_stl10":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet50_50-epochs_stl10/checkpoint_0040.pth.tar'
#     else:
#         return 'Path not recognized'
#
# def paths_models_trained_vm(name_model: str):
#     if name_model == "simclr_res18_stl10_trained_raw":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_raw/simclr_res18_stl10_model.pth'
#     elif name_model == "simclr_res18_cifar10_trained_raw":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_raw/simclr_res18_cifar10_model.pth'
#     elif name_model == "simclr_res50_stl10_trained_raw":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_raw/simclr_res50_stl10_model.pth'
#     elif name_model == "simclr_res18_stl10_trained_validation_growth":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_validation_growth/simclr_res18_stl10_model.pth'
#     elif name_model == "simclr_res18_cifar10_trained_validation_growth":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_validation_growth/simclr_res18_cifar10_model.pth'
#     elif name_model == "simclr_res50_stl10_trained_validation_growth":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/trained_validation_growth/simclr_res50_stl10_model.pth'
#     else:
#         return 'Name not recognized'
#
#
# def paths_features_vm(name_features: str, model_name: str = None, folder: str = None):
#     if name_features == "simclr_res18_stl10_val":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/simclr/{folder}/feat_simclr_res18_stl10_val.npz'
#     elif name_features == "simclr_res18_stl10_test":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/simclr/{folder}/feat_simclr_res18_stl10_test.npz'
#     elif name_features == "simclr_res18_cifar10_val":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/simclr/{folder}/feat_simclr_res18_cifar10_val.npz'
#     elif name_features == "simclr_res18_cifar10_test":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/simclr/{folder}/feat_simclr_res18_cifar10_test.npz'
#     elif name_features == "simclr_res50_stl10_val":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/simclr/{folder}/feat_simclr_res50_stl10_val.npz'
#     elif name_features == "simclr_res50_stl10_test":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/simclr/{folder}/feat_simclr_res50_stl10_test.npz'
#     elif name_features == "normal_resnet18_val":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/resnet/feat_normal_res18_val.npz'
#     elif name_features == "normal_resnet18_test":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/resnet/feat_normal_res18_test.npz'
#     elif name_features == "normal_resnet50_val":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/resnet/feat_normal_res50_val.npz'
#     elif name_features == "normal_resnet50_test":
#         return '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/resnet/feat_normal_res50_test.npz'
#     elif name_features == "dino_val":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/dino/feat_{model_name}_val.npz'
#     elif name_features == "dino_test":
#         return f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/dino/feat_{model_name}_test.npz'
#     else:
#         return 'Path not recognized'
#
# def concat_path (path: str, name: str):
#     return f"{path}/{name}"