import glob
import os
import time
import joblib

import numpy as np
import pandas as pd
import umap
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.mixture import BayesianGaussianMixture

path_features_validation = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_colleagues/feat_dino_vits8_val.npz'
path_features_test = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_colleagues/feat_dino_vits8_test.npz'

images_path_test_ngrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/no_growth'
images_path_test_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/zgrowth'

path_model_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/make_predictions/models/bgm_model.pkl'

LOAD_EXISTING_MODEL = True


# ------------------------------

def load_features(load_path):
    data = np.load(load_path, allow_pickle=True)
    image_names = data["image_names"]
    features = data["features"]
    print(f"Total images loaded: {len(image_names)}")
    print(f"Total features extracted: {len(features)}")
    return image_names, features


def confusion_matrix_display(actual, predicted, component):
    cm = confusion_matrix(actual, predicted)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Growt', 'Growth'])

    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix', fontsize=15, pad=20)
    plt.xlabel('Prediction', fontsize=11)
    plt.ylabel('Actual', fontsize=11)
    plt.gca().xaxis.set_label_position('top')
    plt.gca().xaxis.tick_top()
    plt.gca().figure.subplots_adjust(bottom=0.2)
    plt.gca().figure.text(0.5, 0.05, 'Prediction', ha='center', fontsize=13)
    path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
    os.makedirs(path_save, exist_ok=True)
    plt.savefig(path_save + f"plot_confusion_matrix_save_{component}.png", dpi=300, bbox_inches='tight')
    plt.show()


def show_results(pca_fit, predictions, image_names, type_graph, component):
    df_plot = pd.DataFrame({
        "PC1": pca_fit[:, 0],
        "PC2": pca_fit[:, 1],
        "cluster": predictions,
        "image_name": image_names
    })

    if type_graph == 'scatter':
        a=1
    elif type_graph == 'plot':
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(df_plot['PC1'], df_plot['PC2'], c=df_plot['cluster'], cmap='tab10')
        plt.title("PCA 2D")
        plt.xlabel("PC1")
        plt.ylabel("PC2")

        path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
        os.makedirs(path_save, exist_ok=True)
        plt.savefig(path_save + f"plot_graph_save_{component}.png", dpi=300, bbox_inches='tight')
        plt.show()


def create_simple_labels(images_paths):
    labels = []
    for images_path in images_paths:
        class_name = os.path.basename(os.path.normpath(images_path))
        if class_name.lower() == "no_growth":
            numeric_label = 0
        elif class_name.lower() == "zgrowth" or class_name.lower() == "growth":
            numeric_label = 1
        else:
            raise ValueError(f"Class unkownd: {class_name}")

        images = glob.glob(os.path.join(images_path, "*.AVIF"))
        labels.extend([numeric_label] * len(images))

    return np.array(labels)


def reduce_dim_features(features):
    if features.ndim > 2:
        print(f"[INFO] Flattening features from shape {features.shape}")
        return features.reshape(features.shape[0], -1)
    else:
        return features


def umap_reduce_features(features, n_components, random_state):
    umap_feat = umap.UMAP(n_components=n_components, random_state=random_state, n_jobs=1)
    reduced_feats = umap_feat.fit_transform(features)
    return reduced_feats


def bgm_predictions(features_val, features_test, n_clusters, random_state, use_fit_predict, model_path, load_only):
    bgm = None

    if load_only:
        if os.path.exists(model_path):
            print(f"Loading BGM from  {model_path}")
            bgm = joblib.load(model_path)
        else:
            raise FileNotFoundError(
                f"File from model dont exist: {model_path}")

    else:
        print("Training BGM")
        bgm = BayesianGaussianMixture(n_components=n_clusters, weight_concentration_prior=1e-3,
                                      random_state=random_state)

        if use_fit_predict:
            bgm.fit(features_test)
        else:
            bgm.fit(features_val)

        if model_path:
            print(f"Saving model:  {model_path}")
            directory = os.path.dirname(model_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            joblib.dump(bgm, model_path)

    labels = bgm.predict(features_test)

    return labels


def predictions_umap_bgm(features_extracted_val, features_extracted_test, n_components, use_fit_predict,
                         load_model_flag):
    random_state = 42

    if use_fit_predict:
        reduce_features_val = None
    else:
        features_val = reduce_dim_features(features_extracted_val)
        reduce_features_val = umap_reduce_features(features_val, n_components, random_state)

    features_test = reduce_dim_features(features_extracted_test)
    reduce_features_test = umap_reduce_features(features_test, n_components, random_state)

    pred = bgm_predictions(
        features_val=reduce_features_val,
        features_test=reduce_features_test,
        n_clusters=2,
        random_state=random_state,
        use_fit_predict=use_fit_predict,
        model_path=path_model_save,
        load_only=load_model_flag
    )

    return pred, reduce_features_test


def clustering():


    _, features_loaded_val = load_features(path_features_validation)
    image_names_test, features_loaded_test = load_features(path_features_test)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
    ]

    n = 4

    labels_images = create_simple_labels(images_path_labels)

    start_timer = time.time()

    pred, dim_reduction_feat = predictions_umap_bgm(
        features_loaded_val,
        features_loaded_test,
        n,
        False,
        LOAD_EXISTING_MODEL
    )

    print(classification_report(labels_images, pred))

    confusion_matrix_display(labels_images, pred, component=n)

    type_graph = ['scatter', 'plot']
    show_results(dim_reduction_feat, pred, image_names_test, type_graph[1], component=n)

    finnish_timer = time.time()
    elapsed_total = finnish_timer - start_timer
    print(f"=== Total Time: {elapsed_total:.2f} seconds ===")


if __name__ == '__main__':
    clustering()