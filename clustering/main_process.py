import time

from IPython.utils.io import raw_print
from sklearn.metrics import classification_report
from sympy.integrals.heurisch import components

from clustering.components.pca_bgm import predictions_pca_bgm
from clustering.components.pca_gmm import predictions_pca_gmm
from clustering.components.pca_kmeans import predictions_pca_kmeans
from clustering.components.fact_anal_bgm import predictions_fact_anal_bgm
from clustering.components.fact_anal_gmm import predictions_fact_anal_gmm
from clustering.components.fact_anal_kmeans import predictions_fact_anal_kmeans
from clustering.components.umap_bgm import predictions_umap_bgm
from clustering.components.umap_gmm import predictions_umap_gmm
from clustering.components.umap_kmeans import predictions_umap_kmeans

from data.elements.labels import create_simple_labels
from features.elements.load_features import load_features
from other_utils.elements.label_switch import get_best_clustering_metrics
from other_utils.elements.paths_vm import *
from other_utils.elements.show_confusion_matrix import confusion_matrix_display
from other_utils.elements.show_results import show_results
from other_utils.elements.show_wrong_predictions import show_wrong_image_names

images_path_test_ngrowth = paths_datasets_vm('anomaly_test_ngrowth')
images_path_test_zgrowth = paths_datasets_vm('anomaly_test_zgrowth')

def clustering(clustering_methods, path_features_val, path_features_test, use_fit_predict:bool, numbers_dim_redu, do_fit, model_path):

    start_timer = time.time()

    if use_fit_predict:
        features_loaded_val = None
    else:
        _, features_loaded_val = load_features(path_features_val)

    image_names_test, features_loaded_test = load_features(path_features_test)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
    ]

    labels_images = create_simple_labels(images_path_labels)
    #2, 4, 6, 8, 10, 20, 32, 64, 128, 256
    for n in numbers_dim_redu:
        raw_pred, dim_reduction_feat = clustering_methods(features_loaded_val, features_loaded_test, n, use_fit_predict, do_fit, model_path)
        print(f"Number component: {n}")

        best_pred = get_best_clustering_metrics(labels_images, raw_pred, model_name=clustering_methods.__name__)

        print(classification_report(labels_images, raw_pred))

        show_wrong_image_names(labels_images, raw_pred, image_names_test)

        confusion_matrix_display(labels_images, best_pred, component= n)

        type_graph = ['2d', '3d']

        #show_results(dim_reduction_feat, best_pred, image_names_test, type_graph[0], component=n, name_clustering=clustering_methods.__name__)

    finnish_timer = time.time()

    elapsed_total = finnish_timer - start_timer
    print(f"=== Total Time: {elapsed_total:.2f} seconds ===")


if __name__ == '__main__':

    '''
    SIMCLR NO FINETUNE IN HERE 
    '''

    # path_features_val = paths_features_vm('simclr_res18_stl10_val', folder='no_finetune')
    # path_features_test = paths_features_vm('simclr_res18_stl10_test', folder='no_finetune')
    # model_name = 'simclr_res18_stl10_no_finetune'

    # path_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='no_finetune')
    # path_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='no_finetune')
    # model_name = 'simclr_res18_cifar10_no_finetune'

    # path_features_val = paths_features_vm('simclr_res50_stl10_val', folder='no_finetune')
    # path_features_test = paths_features_vm('simclr_res50_stl10_test', folder='no_finetune')
    # model_name = 'simclr_res50_stl10_fno_finetune'

    '''
    SIMCLR FINETUNE SMALL DATA IN HERE 
    '''
    #
    # path_features_val = paths_features_vm('simclr_res18_stl10_val', folder='finetune_small_data')
    # path_features_test = paths_features_vm('simclr_res18_stl10_test', folder='finetune_small_data')
    # model_name = 'simclr_res18_stl10_finetune_small_data'

    # path_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='finetune_small_data')
    # path_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='finetune_small_data')
    # model_name = 'simclr_res18_cifar10_finetune_small_data'

    # path_features_val = paths_features_vm('simclr_res50_stl10_val', folder='finetune_small_data')
    # path_features_test = paths_features_vm('simclr_res50_stl10_test', folder='finetune_small_data')
    # model_name = 'simclr_res50_stl10_finetune_small_data'

    '''
    SIMCLR FINETUNE LARGE DATA IN HERE 
    '''

    # path_features_val = paths_features_vm('simclr_res18_stl10_val', folder='finetune_large_data')
    # path_features_test = paths_features_vm('simclr_res18_stl10_test', folder='finetune_large_data')
    # model_name = 'simclr_res18_stl10_finetune_large_data'

    # path_features_val = paths_features_vm('simclr_res18_cifar10_val', folder='finetune_large_data')
    # path_features_test = paths_features_vm('simclr_res18_cifar10_test', folder='finetune_large_data')
    # model_name = 'simclr_res18_cifar10_finetune_large_data'
    #
    # path_features_val = paths_features_vm('simclr_res50_stl10_val', folder='finetune_large_data')
    # path_features_test = paths_features_vm('simclr_res50_stl10_test', folder='finetune_large_data')
    # model_name = 'simclr_res50_stl10_finetune_large_data'

    '''
    RESNET ONLY IN HERE
    '''

    # path_features_val = paths_features_vm('normal_resnet18_val')
    # path_features_test = paths_features_vm('normal_resnet18_test')
    # model_name = 'resnet18'

    path_features_val = paths_features_vm('normal_resnet50_val')
    path_features_test = paths_features_vm('normal_resnet50_test')
    model_name = 'resnet50'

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

    # model_pos = 0
    # path_features_val = paths_features_vm('dino_val', model_names_dino[model_pos])
    # path_features_test = paths_features_vm('dino_test', model_names_dino[model_pos])
    # model_name = model_names_dino[model_pos]

    use_fit_predict= True
    do_fit = True

    functions = [
        # predictions_pca_kmeans,
        # predictions_pca_gmm,
        # predictions_pca_bgm,
        # predictions_fact_anal_kmeans,
        predictions_fact_anal_gmm,
        # predictions_fact_anal_bgm,
        # predictions_umap_kmeans,
        # predictions_umap_gmm,
        # predictions_umap_bgm,

    ]

    for function in functions:
        print(f"{function}")
        clustering(clustering_methods=function, path_features_val=path_features_val,
                   path_features_test=path_features_test, use_fit_predict=use_fit_predict, numbers_dim_redu=[2], do_fit= do_fit,
                   model_path=f'/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/clustering_models/{model_name}/{function.__name__}/model.pkl')
    #[2, 4, 6, 8, 10, 20, 32, 64]
