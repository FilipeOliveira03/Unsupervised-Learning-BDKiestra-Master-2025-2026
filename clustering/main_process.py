from sklearn.metrics import classification_report
from sympy.integrals.heurisch import components

from clustering.components.pca_bgm import predictions_pca_bgm
from clustering.components.pca_gmm import predictions_pca_gmm
from clustering.components.pca_kmeans import predictions_pca_kmeans
from clustering.components.tsne_bgm import predictions_tsne_bgm
# from clustering.components.pca_spectral_clust import predictions_pca_spec_clust
from clustering.components.tsne_gmm import predictions_tsne_gmm
from clustering.components.tsne_kmeans import predictions_tsne_kmeans
from clustering.components.umap_bgm import predictions_umap_bgm
from clustering.components.umap_gmm import predictions_umap_gmm
from clustering.components.umap_kmeans import predictions_umap_kmeans
# from clustering.components.umap_spec_clustering import predictions_umap_spec_clust
from clustering.elements.clustering.bgm import bgm_predictions
from data.elements.labels import create_simple_labels
from features.elements.load_features import load_features
from other_utils.elements.paths_vm import *
from other_utils.elements.show_confusion_matrix import confusion_matrix_display
from other_utils.elements.show_pca_results import show_results
from other_utils.elements.show_wrong_predictions import show_wrong_image_names

images_path_test_ngrowth = paths_datasets_vm('anomaly_test_ngrowth')
images_path_test_zgrowth = paths_datasets_vm('anomaly_test_zgrowth')

def clustering(clustering_methods, path_features_val, path_features_test):
    _ , features_loaded_val = load_features(path_features_val)
    image_names_test, features_loaded_test = load_features(path_features_test)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
    ]

    labels_images = create_simple_labels(images_path_labels)
    #2, 4, 6, 8, 10, 20, 32, 64, 128, 256
    for n in [2, 4, 6, 8, 10, 20, 32, 64, 128, 256]:
        pred, dim_reduction_feat = clustering_methods(features_loaded_val, features_loaded_test, n)
        print(f"Number component: {n}")
        print(classification_report(labels_images, pred))


        #show_wrong_image_names(labels_images, pred, image_names)

        confusion_matrix_display(labels_images, pred, component= n)

        type_graph = ['scatter', 'plot']

        show_results(dim_reduction_feat, pred, image_names_test, type_graph[1], component=n)

if __name__ == '__main__':
    # path_features = paths_features_vm('simclr_res18_stl10')
    # path_features = paths_features_vm('simclr_res18_cifar10')
    # path_features = paths_features_vm('simclr_res50_stl10')

    # path_features_val = paths_features_vm('normal_resnet18_val')
    # path_features_test = paths_features_vm('normal_resnet18_test')

    '''
        SIMCLR NO FINETUNE IN HERE 
    '''

    # path_save_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='no_finetune')
    # path_save_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='no_finetune')

    # path_save_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='no_finetune')
    # path_save_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='no_finetune')
    #
    # path_save_features_val = paths_features_vm('simclr_res50_stl10_val', folder='no_finetune')
    # path_save_features_test = paths_features_vm('simclr_res50_stl10_test', folder='no_finetune')

    '''
        RESNET ONLY IN HERE
    '''

    # path_features_val = paths_features_vm('normal_resnet50_val')
    # path_features_test = paths_features_vm('normal_resnet50_test')

    '''
        DINO IN HERE
    '''
    model_names_dino = [
        'dino_vits16',
        'dino_vits8',
        'dino_vitb16',
        'dino_resnet50',
        'dinov2_vits14',
        'dinov2_vitb14',
        'dinov2_vitl14',
        'dinov2_vitg14',
    ]

    model_pos = 1
    path_features_val = paths_features_vm('dino_val', model_names_dino[model_pos])
    path_features_test = paths_features_vm('dino_test', model_names_dino[model_pos])



    a = 1

    if a == 1:
        clustering(clustering_methods=predictions_pca_kmeans, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 2:
        clustering(clustering_methods=predictions_pca_gmm, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 3:
        clustering(clustering_methods=predictions_pca_bgm, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 4:
        clustering(clustering_methods=predictions_tsne_kmeans, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 5:
        clustering(clustering_methods=predictions_tsne_gmm, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 6:
        clustering(clustering_methods=predictions_tsne_bgm, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 7:
        clustering(clustering_methods=predictions_umap_bgm, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 8:
        clustering(clustering_methods=predictions_umap_gmm, path_features_val=path_features_val, path_features_test=path_features_test)
    if a == 9:
        clustering(clustering_methods=predictions_umap_kmeans, path_features_val=path_features_val, path_features_test=path_features_test)
