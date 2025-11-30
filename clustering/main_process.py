from sklearn.metrics import classification_report
from sympy.integrals.heurisch import components

from clustering.components.kernelpca_gmm import predictions_kernelpca_gmm
from clustering.components.pca_dbscan import predictions_pca_dbscan
from clustering.components.pca_gmm import predictions_pca_gmm
from clustering.components.pca_kmeans import predictions_pca_kmeans
from clustering.components.pca_spectral_clust import predictions_pca_spec_clust
from clustering.components.truncated_svd_gmm import predictions_truncated_svd_gmm
from clustering.components.tsne_gmm import predictions_tsne_gmm
from clustering.components.umap_gmm import predictions_umap_gmm
from clustering.components.umap_hdscan import predictions_umap_hdscan
from clustering.components.umap_spec_clustering import predictions_umap_spec_clust
from data.elements.labels import create_simple_labels
from features.elements.load_features import load_features
from other_utils.elements.paths_vm import *
from other_utils.elements.show_confusion_matrix import confusion_matrix_display
from other_utils.elements.show_pca_results import show_results
from other_utils.elements.show_wrong_predictions import show_wrong_image_names

images_path_test_ngrowth = paths_datasets_vm('anomaly_test_ngrowth')
images_path_test_zgrowth = paths_datasets_vm('anomaly_test_zgrowth')

def clustering(clustering_methods, path_features):
    image_names, features_loaded = load_features(path_features)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
    ]

    labels_images = create_simple_labels(images_path_labels)
    #2, 4, 6, 8, 10, 20, 32, 64, 128, 256
    for n in [8]:
        pred, dim_reduction_feat = clustering_methods(features_loaded, n)
        print(f"Number component: {n}")
        print(classification_report(labels_images, pred))

        show_wrong_image_names(labels_images, pred, image_names)

        confusion_matrix_display(labels_images, pred, component= n)

        type_graph = ['scatter', 'plot']

        show_results(dim_reduction_feat, pred, image_names, type_graph[1], component=n)

if __name__ == '__main__':
    # path_features = paths_features_vm('simclr_res18_stl10')
    # path_features = paths_features_vm('simclr_res18_cifar10')
    # path_features = paths_features_vm('simclr_res50_stl10')
    path_features = paths_features_vm('dino')

    a = 1
    if a == 1:
        clustering(clustering_methods=predictions_umap_gmm, path_features=path_features)
    if a == 2:
        clustering(clustering_methods=predictions_kernelpca_gmm, path_features=path_features)
    if a == 3:
        clustering(clustering_methods=predictions_pca_gmm, path_features=path_features)
    if a == 4:
        clustering(clustering_methods=predictions_truncated_svd_gmm, path_features=path_features)
    if a == 5:
        clustering(clustering_methods=predictions_pca_dbscan, path_features=path_features)
    if a == 6:
        clustering(clustering_methods=predictions_pca_kmeans, path_features=path_features)
    if a == 7:
        clustering(clustering_methods=predictions_pca_spec_clust, path_features=path_features)

    if a == 8:
        clustering(clustering_methods=predictions_umap_spec_clust, path_features=path_features)

    if a == 9:
        clustering(clustering_methods=predictions_tsne_gmm, path_features=path_features)