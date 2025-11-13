import torch
from boto3 import client
from sklearn.metrics import classification_report

from clustering.components.pca_gmm import predictions_pca_gmm
from data.elements.labels import create_simple_labels
from data.elements.load_data import get_data_dataloader, get_data_dataloader_aug
from features.components.create_feat_simclr import process_get_features_simclr
from features.elements.load_features import load_features
from features.elements.simclr.load_simclr import load_model_simclr
from features.elements.simclr.train_simclr import training_simclr
from other_utils.elements.show_confusion_matrix import confusion_matrix_display
from other_utils.elements.show_pca_results import show_results
from other_utils.elements.show_wrong_predictions import show_wrong_image_names


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


images_path_val_ngrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/no_growth'
images_path_val_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'

images_path_test_ngrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/no_growth'
images_path_test_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/zgrowth'

images_path_growth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/growth_no-growth_set/growth'


def training ():

    model_name_save = "simclr_resnet18_model_3.pth"

    dataset = [
        #get_data_dataloader_aug(images_path_val_ngrowth),
        #get_data_dataloader_aug(images_path_val_zgrowth),
        get_data_dataloader_aug(images_path_growth),
    ]

    simclr_model = load_model_simclr(device)

    # print(simclr_model)

    training_simclr(dataset, simclr_model, device, model_name_save)




def feature_extraction():

    path_save_features_simclr = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/features_extracted_simclr_4.npz'

    path_load_simclr_train_model = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/simclr_resnet18_model_3.pth'
    path_load_downloaded_trained_simclr_resnet18_stl10 = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet18_100-epochs_stl10/checkpoint_0100.pth.tar'
    path_load_downloaded_trained_simclr_resnet18_cifar10 = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet18_100-epochs_cifar10/checkpoint_0100.pth.tar'
    path_load_downloaded_trained_simclr_resnet50_stl10= '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/models/pretrained_download/resnet50_50-epochs_stl10/checkpoint_0040.pth.tar'

    dataset = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
        #get_data_dataloader(images_path_growth),
    ]

    simclr_model = load_model_simclr(device)

    checkpoint = torch.load(path_load_downloaded_trained_simclr_resnet50_stl10, map_location='cpu')

    # O dicionário de pesos está dentro de "state_dict"
    state_dict = checkpoint['state_dict']

    # Alguns checkpoints guardam chaves com prefixo "module." (de DataParallel)
    # Vamos removê-los para garantir compatibilidade
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    # Agora carrega os pesos
    simclr_model.load_state_dict(new_state_dict, strict=False)

    # state_dict = torch.load(path_load_simclr_train_model, map_location=torch.device('cuda'))
    # simclr_model.load_state_dict(state_dict)
    #
    # missing, unexpected = simclr_model.load_state_dict(state_dict, strict=False)
    # print("Missing keys:", missing)
    # print("Unexpected keys:", unexpected) #empty means that its corrected loaded

    process_get_features_simclr(dataset, simclr_model,device, path_save_features_simclr)


def clustering():
    path_save_features_simclr = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/features_extracted_simclr_4.npz'

    image_names, features_loaded = load_features(path_save_features_simclr)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
        #images_path_growth
    ]

    labels_images = create_simple_labels(images_path_labels)

    # aqui o n melhor é o 6, [2, 4, 6, 8, 10, 20, 50]
    for n in [2, 4, 6, 8, 10, 20]:
        pred, pca_fit = predictions_pca_gmm(features_loaded, n)

        print(classification_report(labels_images, pred))

        #show_wrong_image_names(labels_images, pred, image_names)

        confusion_matrix_display(labels_images, pred)

        type_graph = ['scatter', 'plot']

        show_results(pca_fit, pred, image_names, type_graph[1])

def process(train = False, extract_features = False, cluster = False):
    if train:
        training()
    if extract_features:
        feature_extraction()
    if clustering:
        clustering()


if __name__ == '__main__':
    process(train = False, extract_features = True, cluster=True)