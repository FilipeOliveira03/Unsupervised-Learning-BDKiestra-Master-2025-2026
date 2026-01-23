import glob
import os
import joblib
import pandas as pd
import numpy as np
import torch
import shutil
from PIL import Image
from sklearn.mixture import BayesianGaussianMixture
from torch.utils.data import TensorDataset, DataLoader
from torchvision import transforms

# ================= CONFIGURATIONS =================

# 1. Pasta de ONDE vêm as imagens originais para prever
input_images_dir = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/make_predictions/input_images'

# 2. Pasta ONDE as imagens organizadas serão guardadas
output_sorted_dir = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/make_predictions/predictions_input_images'

# 3. Pasta ONDE estão os modelos .pkl
model_load_dir = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/make_predictions/models'


# ================= UTILITY FUNCTIONS =================

def load_model_dino(model_name, device):
    print(f"[DINO] Loading model {model_name} via Torch Hub...")
    repo = 'facebookresearch/dino:main'
    model = torch.hub.load(repo, model_name)
    model.to(device)
    model.eval()
    return model


def get_inference_dataloader(images_path, batch_size=32):
    preprocess = transforms.Compose([
        transforms.CenterCrop(1710),
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_tensors = []
    image_names = []

    # Check extensions
    valid_extensions = ("*.avif", "*.jpg", "*.jpeg", "*.png", "*.bmp")
    files = []
    for ext in valid_extensions:
        files.extend(glob.glob(os.path.join(images_path, ext)))
        files.extend(glob.glob(os.path.join(images_path, ext.upper())))

    if not files:
        print(f"WARNING: No images found in {images_path}")
        return None, []

    print(f"Processing {len(files)} images for prediction...")

    for path in sorted(files):
        try:
            img = Image.open(path).convert("RGB")
            img_tensor = preprocess(img)
            image_tensors.append(img_tensor)
            image_names.append(os.path.basename(path))
        except Exception as e:
            print(f"Error reading {path}: {e}")

    if not image_tensors:
        return None, []

    dataset = TensorDataset(torch.stack(image_tensors))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return dataloader, image_names


def extract_features_inference(dataloader, image_names, device, model):
    features_list = []

    print("Extracting features from new images (DINO)...")
    with torch.no_grad():
        for batch in dataloader:
            imgs = batch[0].to(device)
            outputs = model(imgs)
            features_list.append(outputs.cpu())

    if not features_list:
        return None

    features_tensor = torch.cat(features_list)
    features_flat = features_tensor.flatten(start_dim=1).numpy()

    return features_flat


# ================= MAIN PIPELINE =================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Trained Models (UMAP and BGM)
    umap_path = os.path.join(model_load_dir, 'umap_model.pkl')
    bgm_path = os.path.join(model_load_dir, 'bgm_model.pkl')

    if not os.path.exists(umap_path) or not os.path.exists(bgm_path):
        print("CRITICAL ERROR: .pkl models not found!")
        print(f"Checked in: {model_load_dir}")
        print("Please ensure 'umap_model.pkl' and 'bgm_model.pkl' are in that folder.")
        return

    print(f"Loading UMAP from: {umap_path}")
    reducer = joblib.load(umap_path)

    print(f"Loading BGM from: {bgm_path}")
    bgm = joblib.load(bgm_path)

    # 2. Load DINO Model
    dino_model = load_model_dino('dino_vits16', device)

    # 3. Load NEW Images
    dataloader, new_image_names = get_inference_dataloader(input_images_dir)
    if dataloader is None:
        return

    # 4. Extract Features
    new_features = extract_features_inference(dataloader, new_image_names, device, dino_model)

    # 5. Projection and Prediction
    print("Projecting new images into existing UMAP space...")
    new_features_umap = reducer.transform(new_features)

    print("Calculating predictions (BGM)...")
    predictions = bgm.predict(new_features_umap)
    probs = bgm.predict_proba(new_features_umap)

    # 6. Organize and Save Results
    print("\nStarting to organize images...")

    # --- CLEANING OLD OUTPUTS ---
    if os.path.exists(output_sorted_dir):
        print(f"Cleaning old results from: {output_sorted_dir}")
        try:
            shutil.rmtree(output_sorted_dir)
        except OSError as e:
            print(f"Error cleaning directory: {e}")
            # Se falhar a apagar tudo, tenta continuar na mesma

    # Recria a pasta principal
    os.makedirs(output_sorted_dir, exist_ok=True)

    results = []

    # Create subdirectories
    dir_0 = os.path.join(output_sorted_dir, "0_no_growth")
    dir_1 = os.path.join(output_sorted_dir, "1_growth")

    os.makedirs(dir_0, exist_ok=True)
    os.makedirs(dir_1, exist_ok=True)

    # Loop for sorting (NO PRINTS inside loop)
    count = 0

    for name, pred, prob in zip(new_image_names, predictions, probs):
        confidence = prob[pred] * 100
        count += 1

        results.append({
            "Image": name,
            "Cluster_Prediction": pred,
            "Confidence_Percentage": round(confidence, 2)
        })

        src_path = os.path.join(input_images_dir, name)

        # MUDANÇA AQUI: Usar shutil.copy em vez de copy2 para evitar erros de permissão
        if pred == 0:
            dst_path = os.path.join(dir_0, name)
            try:
                shutil.copy(src_path, dst_path)
            except Exception as e:
                a = 1

        elif pred == 1:
            dst_path = os.path.join(dir_1, name)
            try:
                shutil.copy(src_path, dst_path)
            except Exception as e:
                a=1
        else:

            other_dir = os.path.join(output_sorted_dir, f"{pred}_other")
            os.makedirs(other_dir, exist_ok=True)
            try:
                shutil.copy(src_path, os.path.join(other_dir, name))
            except Exception as e:
                a=1

    print(f"Finished organizing {count} images.")

    # Save CSV Summary
    if results:
        df_results = pd.DataFrame(results)
        output_csv = os.path.join(output_sorted_dir, 'predictions_results.csv')
        df_results.to_csv(output_csv, index=False)
        print("=" * 60)
        print(f"\nResults summary saved to:\n{output_csv}")
        print(f"Images organized successfully in:\n{output_sorted_dir}")
    else:
        print("No results to save.")


if __name__ == '__main__':
    main()