# Self-Supervised Anomaly Detection Project

This project implements an anomaly detection pipeline using Self-Supervised Learning (SSL) models (SimCLR, DINO) and standard backbones (ResNet). It compares feature extraction methods combined with dimensionality reduction and clustering algorithms.

## ⚠️ Important Prerequisites

1. **Root Directory:** To use this project, you must set the folder **`PROJECT`** as the **root** directory in your IDE or terminal.
2. **Path Configuration:** You **must** configure the file `other_utils/elements/paths_vm.py` before running any script (see Configuration section below).

---

## 📦 Installation

To run this project, you need to create a specific Conda environment using **Python 3.12.11** and install the exact requirements.

```bash
# 1. Create the environment
conda create -n dino_model python=3.12.11

# 2. Activate the environment
conda activate dino_model

# 3. Install dependencies
pip install -r requirements_exact.txt
```

---

## 📂 Project Structure

The project is divided into 5 main components:

### 1. Data (`data/`)

Handles data loading and processing.

* **`elements/load_data.py`**: Contains the dataloaders. It applies necessary augmentations (crucial for SimCLR training) and optimizes loading speed.
* **`elements/labels.py`**: Generates simple labels based on file paths to evaluate model performance.

---

### 2. Features (`features/`)

Manages feature extraction from various models.

* **`main_process.py`**: Central script for extracting and saving features from all tested models (SimCLR, ResNet, DINO).
* **`components/`**: Logic linking the models to the extraction process.
* **`elements/`**: Core model implementations:

  * **`Dino/`**: `load_dino.py`, `extract_features_dino.py`
  * **`resnet/`**: `load_resnet18.py`, `extract_features_resnet18.py`
  * **`SimCLR/`**: `load_simclr.py`, `extract_features_simclr.py`, `train_simclr.py` (fine-tuning)

---

### 3. Clustering (`clustering/`)

Handles dimensionality reduction and clustering logic.

* **`main_process.py`**:

  * Loads extracted features
  * Tracks execution time
  * **Detects inverted labels** and automatically switches them if accuracy < 50%
  * Generates metrics (Classification Report and Confusion Matrix)

* **`components/`**: Combinations of Dimensionality Reduction + Clustering methods. Supports `fit_predict` or `fit` + `predict` workflows.

* **`elements/`**:

  * **`clustering/`**: K-Means, GMM, BGM
  * **`dime_reduce/`**: PCA, UMAP, Factor Analysis
  * **`utils/`**: Helper functions (e.g., reshaping feature vectors)

---

### 4. Other Utils (`other_utils/`)

General helper functions used throughout the project.

* **`elements/paths_vm.py`**: **CRITICAL FILE**. Defines dataset paths and save locations.
* **`Label_switch.py`**: Corrects inverted cluster labels.
* **`show_confusion_matrix.py`**: Plots confusion matrices.
* **`show_results.py`**: Visualizes results in 2D or 3D.
* **`show_wrong_predictions.py`**: Displays misclassified images.
* **`visualize_crop_images.py`**: Shows image crops used during augmentation.
* **`paper_visualization.py`**: Generates diagrams for documentation or papers.

---

### 5. Pipelines (`pipelines/`)

End-to-end execution scripts.

* **`dinovits16_umap_bgm.py`**: Best-performing pipeline (DINO → UMAP → BGM).
* **`load_bgm_predictions.py`**: Loads precomputed models and predictions for fast visualization.

---

## ⚙️ Configuration

Before running any script, open:

```
other_utils/elements/paths_vm.py
```

Update the returned paths according to your local setup:

* `paths_datasets_vm`: Validation and test image paths
* `paths_models_weights_dowmloaded`: Pre-trained model weights
* `paths_features_vm`: Location to save/load extracted `.npz` feature files

---

## 🚀 How to Run

### Run the Best Pipeline (End-to-End)

```bash
python pipelines/dinovits16_umap_bgm.py
```

Or load existing predictions:

```bash
python pipelines/load_bgm_predictions.py
```

