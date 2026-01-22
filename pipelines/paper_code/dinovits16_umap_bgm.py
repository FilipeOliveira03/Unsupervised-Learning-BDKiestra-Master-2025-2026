import glob
import os
import time

import numpy as np
import pandas as pd
import torch
import umap
from PIL import Image
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sympy.physics.quantum.tests.test_cartesian import px
from torch.utils.data import TensorDataset, DataLoader
from torchvision import transforms

os.environ['UMAP_RANDOM_STATE'] = '42'


images_path_val_ngrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/no_growth'
images_path_val_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/val/zgrowth'

images_path_test_ngrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/no_growth'
images_path_test_zgrowth = '/media/public_data/datasets/internal/image/object_detection/BDKiestra/Project_1/WP2/Final_Anomaly_Dataset/test/zgrowth'

path_features_validation = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_colleagues/feat_dino_vits8_val_total.npz'
path_features_test = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/features_colleagues/feat_dino_vits8_test_total.npz'

model_save_dir = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/clustering_model_colleagues/'

def load_model_dino(model_name, device):
    # Constrói o caminho completo do ficheiro (ex: .../dino_vits16.pth)
    save_path = os.path.join(model_save_dir, f"{model_name}.pth")

    repodir_dino = 'facebookresearch/dino:main'
    model = torch.hub.load(repodir_dino, model_name)

    # Cria a pasta se não existir e guarda
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model, save_path)
    print("Dino saved")

    model.to(device)
    return model

def get_data_dataloader(images_path: str, batch_size = 128):

    preprocess_normal = transforms.Compose([
        transforms.CenterCrop(1710),
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_normal_tensors = []
    image_names = []

    for fname in sorted(os.listdir(images_path)):
        if fname.lower().endswith(".avif"):
            path = os.path.join(images_path, fname)

            img = Image.open(path).convert("RGB")
            img_tensor = preprocess_normal(img)

            image_normal_tensors.append(img_tensor)
            image_names.append(fname)

    dataset = TensorDataset(torch.stack(image_normal_tensors))
    print(f"Dataset: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    return dataloader, image_names

def extract_features_dino(datasets, device, dino_model):
    image_names = []
    features_extracted = []

    dino_model.to(device)
    dino_model.eval()

    with torch.no_grad():
        for dataloader, batch_image_names in datasets:
            name_idx = 0

            for imgs_batch in dataloader:
                imgs_all = imgs_batch[0]

                for single_img in imgs_all:

                    single_img = single_img.to(device)

                    if single_img.dim() == 3:
                        single_img = single_img.unsqueeze(0)

                    if name_idx < len(batch_image_names):
                        img_name = batch_image_names[name_idx]
                        image_names.append(img_name)
                        name_idx += 1

                    outputs = dino_model(single_img)

                    features_extracted.append(outputs.cpu().flatten())

    features_tensor = torch.stack(features_extracted)

    print(f"Total images: {len(image_names)}")
    print(f"Feature matrix shape: {features_tensor.shape}")

    return image_names, features_tensor

def save_features(image_names, features_extracted, save_path):

    features_extracted_np = np.array(features_extracted)
    image_names_np = np.array(image_names)

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None

    np.savez_compressed(save_path, image_names=image_names_np, features=features_extracted_np)

    print(f"Saved features extracted in {save_path}")

def feature_extraction():

    print("Feature extraction")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino_model = load_model_dino('dino_vits16', device)

    dataset_val = [
        get_data_dataloader(images_path_val_ngrowth),
        get_data_dataloader(images_path_val_zgrowth),
    ]

    image_names, features_extracted = extract_features_dino(dataset_val, device, dino_model)

    save_features(image_names, features_extracted, path_features_validation)

    dataset_test = [
        get_data_dataloader(images_path_test_ngrowth),
        get_data_dataloader(images_path_test_zgrowth),
    ]

    image_names_test, features_extracted_test = extract_features_dino(dataset_test, device, dino_model)

    save_features(image_names_test, features_extracted_test, path_features_test)

def load_features(load_path):

    data = np.load(load_path, allow_pickle=True)

    image_names = data["image_names"]
    features = data["features"]

    print(f"Total images: {len(image_names)}")
    print(f"Total feat extracted: {len(features)}")

    return image_names, features

def create_simple_labels(images_paths):

    # 0 -> no_growth
    # 1 -> growth

    labels = []

    for images_path in images_paths:
        class_name = os.path.basename(os.path.normpath(images_path))

        # Converte para 0 ou 1
        if class_name.lower() == "no_growth":
            numeric_label = 0
        elif class_name.lower() == "zgrowth" or class_name.lower() == "growth":
            numeric_label = 1
        else:
            raise ValueError(f"Classe desconhecida: {class_name}")

        images = glob.glob(os.path.join(images_path, "*.AVIF"))

        labels.extend([numeric_label] * len(images))

    return np.array(labels)

def reduce_dim_features(features):
    if features.ndim > 2:
        return features.reshape(features.shape[0], -1)
    else:
        return features

def umap_reduce_features(features, n_components, random_state):
    umap_feat = umap.UMAP(n_components=n_components, random_state=random_state, n_jobs=1)
    reduced_feats = umap_feat.fit_transform(features)

    return reduced_feats

def bgm_predictions(features_val, features_test, n_clusters, random_state, use_fit_predict):
    bgm = BayesianGaussianMixture(n_components=n_clusters, weight_concentration_prior=1e-3, random_state=random_state)

    if use_fit_predict:
        labels = bgm.fit_predict(features_test)
    else:
        bgm.fit(features_val)
        labels = bgm.predict(features_test)

    return labels

def predictions_umap_bgm(features_extracted_val, features_extracted_test , n_components, use_fit_predict):
    random_state = 42

    if use_fit_predict:
        reduce_features_val = None
    else:
        features_val = reduce_dim_features(features_extracted_val)
        reduce_features_val = umap_reduce_features(features_val, n_components, random_state)

    features_test = reduce_dim_features(features_extracted_test)
    reduce_features_test = umap_reduce_features(features_test, n_components, random_state)

    pred = bgm_predictions(reduce_features_val, reduce_features_test ,2 ,random_state, use_fit_predict)

    return pred, reduce_features_test

def confusion_matrix_display(actual, predicted, component):
    cm = confusion_matrix(actual,predicted)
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
        fig = px.scatter(
            df_plot,
            x="PC1",
            y="PC2",
            color="cluster",
            hover_name="image_name",
            title="(PCA 2D)"
        )


        fig.show()
    elif type_graph == 'plot':
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(df_plot['PC1'], df_plot['PC2'], c=df_plot['cluster'], cmap='tab10')
        plt.title("PCA 2D")
        plt.xlabel("PC1")
        plt.ylabel("PC2")

        # adiciona legenda com os clusters
        #legend = plt.legend(*scatter.legend_elements(), title="Legend")
        #plt.gca().add_artist(legend)
        path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
        plt.savefig(path_save + f"plot_graph_save_{component}.png", dpi=300, bbox_inches='tight')
        plt.show()

def show_wrong_image_names(labels_images, pred, image_names):
    misclassified_idx = np.where(labels_images != pred)[0]

    print("\nincorrect images:")
    for i in misclassified_idx:
        print(f"{image_names[i]} -> true: {labels_images[i]}, pred: {pred[i]}")

def clustering():
    start_timer = time.time()

    _, features_loaded_val = load_features(path_features_validation)

    image_names_test, features_loaded_test = load_features(path_features_test)

    images_path_labels = [
        images_path_test_ngrowth,
        images_path_test_zgrowth,
    ]

    n=4

    labels_images = create_simple_labels(images_path_labels)

    pred, dim_reduction_feat = predictions_umap_bgm(features_loaded_val, features_loaded_test, n, False)

    print(classification_report(labels_images, pred))

    show_wrong_image_names(labels_images, pred, image_names_test)

    confusion_matrix_display(labels_images, pred, component=n)

    type_graph = ['scatter', 'plot']

    show_results(dim_reduction_feat, pred, image_names_test, type_graph[1], component=n)

    finnish_timer = time.time()

    elapsed_total = finnish_timer - start_timer
    print(f"=== Total Time: {elapsed_total:.2f} seconds ===")


if __name__ == '__main__':

    #BEFORE RUNNING, INSTALL THE pip install -r requirements_exact.txt

    feature_extraction()
    clustering()
