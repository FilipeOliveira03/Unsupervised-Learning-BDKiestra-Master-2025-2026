from sklearn.metrics import classification_report

from clustering.components.pca_gmm import predictions_pca_gmm
from clustering.components.pca_spectral_clust import predictions_pca_spec_clust
from clustering.components.umap_gmm import predictions_pca_hdbscan
from data.elements.labels import create_simple_labels
from features.elements.load_features import load_features
from other_utils.elements.paths_vm import *
from other_utils.elements.show_confusion_matrix import confusion_matrix_display
from other_utils.elements.show_pca_results import show_results

images_path_test_ngrowth = paths_datasets_vm('anomaly_test_ngrowth')
images_path_test_zgrowth = paths_datasets_vm('anomaly_test_zgrowth')

def clustering(clustering_methods, path_features):
    image_names, features_loaded = load_features(path_features)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
    ]

    labels_images = create_simple_labels(images_path_labels)
    #2, 4, 6, 8, 10, 20, 50
    for n in [2, 4, 6, 8, 10, 20, 50]:
        pred, dim_reduction_feat = clustering_methods(features_loaded, n)

        print(classification_report(labels_images, pred))

        # show_wrong_image_names(labels_images, pred, image_names)

        confusion_matrix_display(labels_images, pred)

        type_graph = ['scatter', 'plot']

        show_results(dim_reduction_feat, pred, image_names, type_graph[1])

if __name__ == '__main__':
    clustering(clustering_methods=predictions_pca_gmm, path_features=paths_features_vm('simclr_res50_stl10'))