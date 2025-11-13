import numpy as np
from sklearn.metrics import classification_report

from clustering.components.pca_kmeans import predictions_pca_kmeans
from data.elements.labels import create_simple_labels
from data.elements.load_data import get_data_dataloader
from features.components.create_feat_resnet18 import process_get_features_resnet18
from features.elements.load_features import load_features
from other_utils.elements.show_confusion_matrix import confusion_matrix_display
from other_utils.elements.show_pca_results import show_results
from other_utils.elements.show_wrong_predictions import show_wrong_image_names


def process(clustering_only):
    images_path_val_ngrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/no_growth'
    images_path_val_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'

    path_resnet_18 = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_extracted/features_extracted_resnet18.npz'

    if not clustering_only:


        dataset = [
            get_data_dataloader(images_path_val_ngrowth),
            get_data_dataloader(images_path_val_zgrowth),
        ]



        process_get_features_resnet18(dataset, path_resnet_18)

    image_names, features_loaded = load_features(path_resnet_18)

    images_path_labels = [
        images_path_val_ngrowth,
        images_path_val_zgrowth,
    ]

    labels_images = create_simple_labels(images_path_labels)

    # aqui o n melhor é o 2, [2, 4, 6, 8, 10, 20, 50]
    for n in [2]:
        pred, pca_fit = predictions_pca_kmeans(features_loaded, n)

        print(classification_report(labels_images, pred))

        # show_wrong_image_names(labels_images, pred, image_names)

        confusion_matrix_display(labels_images, pred)
        
        type_graph = ['scatter', 'plot']
        
        show_results(pca_fit, pred, image_names, type_graph[1])
    
if __name__ == '__main__':
    process(clustering_only=True)