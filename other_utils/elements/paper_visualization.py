import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# --- IMPORTA AS TUAS FUNÇÕES DE CLUSTERING ---
# Certifica-te que tens o ficheiro umap_gmm.py e a função predictions_umap_gmm
from clustering.components.umap_kmeans import predictions_umap_kmeans
from clustering.components.umap_gmm import predictions_umap_gmm  # <--- NOVO IMPORT
from clustering.components.umap_bgm import predictions_umap_bgm
from features.elements.load_features import load_features
from other_utils.elements.paths_vm import paths_features_vm, paths_datasets_vm
from data.elements.labels import create_simple_labels


def generate_comparative_figure_visuals_paper():
    # 1. Configurar caminhos (Usando o modelo ResNet18 CIFAR-10 No-Finetune que funcionou bem)
    path_val = paths_features_vm('simclr_res18_cifar10_val', folder='no_finetune')
    path_test = paths_features_vm('simclr_res18_cifar10_test', folder='no_finetune')

    # 2. Carregar dados
    print("A carregar features...")
    _, feat_val = load_features(path_val)
    _, feat_test = load_features(path_test)

    # 3. Carregar Labels Verdadeiras (Ground Truth)
    images_path_labels = [
        paths_datasets_vm('anomaly_test_ngrowth'),
        paths_datasets_vm('anomaly_test_zgrowth'),
    ]
    y_true = create_simple_labels(images_path_labels)

    # ==============================================================================
    # PASSO CRÍTICO 1: Obter PREVISÕES em ALTA DIMENSÃO (64 componentes)
    # ==============================================================================

    components = 8
    fit_predict = True
    print(f"A calcular clustering em {components} dimensões...")

    # K-MEANS (64D)
    print("  - K-Means...")
    pred_kmeans_64d, _ = predictions_umap_kmeans(feat_val, feat_test, n_components=components, use_fit_predict=fit_predict,
                                                 do_fit=True, model_path="temp_k.pkl")

    # GMM (64D) - NOVO
    print("  - GMM...")
    pred_gmm_64d, _ = predictions_umap_gmm(feat_val, feat_test, n_components=components, use_fit_predict=fit_predict, do_fit=True,
                                           model_path="temp_g.pkl")

    # BGM (64D)
    print("  - BGM...")
    pred_bgm_64d, _ = predictions_umap_bgm(feat_val, feat_test, n_components=components, use_fit_predict=fit_predict, do_fit=True,
                                           model_path="temp_b.pkl")

    # ==============================================================================
    # PASSO CRÍTICO 2: Obter COORDENADAS UMAP 2D (para desenhar)
    # ==============================================================================
    print("A calcular projeção 2D...")
    # Usamos qualquer um deles apenas para sacar as coordenadas (n_components=2)
    _, coords_2d = predictions_umap_kmeans(feat_val, feat_test, n_components=2, use_fit_predict=False, do_fit=True,
                                           model_path="temp_vis.pkl")

    # ==============================================================================
    # PASSO 3: Corrigir Labels Trocadas (Label Switching)
    # ==============================================================================
    def correct_labels(y_pred, y_true):
        # Verifica se a accuracy é < 50%. Se for, inverte as labels (0->1, 1->0)
        acc = accuracy_score(y_true, y_pred)
        if acc < 0.5:
            return 1 - y_pred
        return y_pred

    print("A corrigir labels...")
    pred_kmeans_final = correct_labels(pred_kmeans_64d, y_true)
    pred_gmm_final = correct_labels(pred_gmm_64d, y_true)  # Correção para GMM
    pred_bgm_final = correct_labels(pred_bgm_64d, y_true)

    # ==============================================================================
    # PASSO 4: Gerar o PAINEL DE 4 IMAGENS
    # ==============================================================================
    df = pd.DataFrame(coords_2d, columns=['UMAP1', 'UMAP2'])

    # Cores: Clean=Verde, Growth=Vermelho
    colors_map = {0: '#2ca02c', 1: '#d62728'}

    # Agora criamos 4 subplots (1 linha, 4 colunas)
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), sharey=True, sharex=True)
    sns.set_style("white")
    sns.set_context("paper", font_scale=1.4)

    # Função auxiliar para não repetir código de plot
    def plot_sub(ax, data, hue, title):
        sns.scatterplot(
            data=data, x='UMAP1', y='UMAP2', hue=hue,
            palette=colors_map, s=15, alpha=0.5, linewidth=0, ax=ax, legend=False
        )
        ax.set_title(title, fontweight='bold', pad=10)
        ax.set_xlabel('UMAP-1')
        if ax == axes[0]:
            ax.set_ylabel('UMAP-2')
        else:
            ax.set_ylabel('')

    # A) Ground Truth
    plot_sub(axes[0], df, y_true, 'A) Ground Truth')

    # B) K-Means
    plot_sub(axes[1], df, pred_kmeans_final, f'B) K-Means ({components}D)')

    # C) GMM - NOVO
    plot_sub(axes[2], df, pred_gmm_final, f'C) GMM ({components}D)')

    # D) BGM
    plot_sub(axes[3], df, pred_bgm_final, f'D) BGM ({components}D)')

    # Legenda Global
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors_map[0], label='Clean / No-Growth',
               markersize=10),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors_map[1], label='Growth', markersize=10)
    ]
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False)

    plt.tight_layout()
    # Guardar em alta resolução
    save_path = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/figure_4_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Gráfico guardado em: {save_path}")
    plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
from matplotlib.lines import Line2D

# --- IMPORTA AS TUAS FUNÇÕES DE CLUSTERING ---
from clustering.components.umap_kmeans import predictions_umap_kmeans
from clustering.components.umap_gmm import predictions_umap_gmm
from clustering.components.umap_bgm import predictions_umap_bgm
from features.elements.load_features import load_features
from other_utils.elements.paths_vm import paths_features_vm, paths_datasets_vm
from data.elements.labels import create_simple_labels


def generate_comparative_figure_visuals_poster():
    # 1. Configurar caminhos
    path_val = paths_features_vm('simclr_res18_cifar10_val', folder='no_finetune')
    path_test = paths_features_vm('simclr_res18_cifar10_test', folder='no_finetune')

    # 2. Carregar dados
    print("A carregar features...")
    _, feat_val = load_features(path_val)
    _, feat_test = load_features(path_test)

    # 3. Carregar Labels Verdadeiras
    images_path_labels = [
        paths_datasets_vm('anomaly_test_ngrowth'),
        paths_datasets_vm('anomaly_test_zgrowth'),
    ]
    y_true = create_simple_labels(images_path_labels)

    # ==============================================================================
    # CÁLCULOS (Mantidos iguais ao original)
    # ==============================================================================
    components = 8
    fit_predict = True
    print(f"A calcular clustering em {components} dimensões...")

    # K-MEANS
    print("  - K-Means...")
    pred_kmeans_64d, _ = predictions_umap_kmeans(feat_val, feat_test, n_components=components,
                                                 use_fit_predict=fit_predict,
                                                 do_fit=True, model_path="temp_k.pkl")

    # GMM
    print("  - GMM...")
    pred_gmm_64d, _ = predictions_umap_gmm(feat_val, feat_test, n_components=components, use_fit_predict=fit_predict,
                                           do_fit=True,
                                           model_path="temp_g.pkl")

    # BGM
    print("  - BGM...")
    pred_bgm_64d, _ = predictions_umap_bgm(feat_val, feat_test, n_components=components, use_fit_predict=fit_predict,
                                           do_fit=True,
                                           model_path="temp_b.pkl")

    # PROJEÇÃO 2D
    print("A calcular projeção 2D...")
    _, coords_2d = predictions_umap_kmeans(feat_val, feat_test, n_components=2, use_fit_predict=False, do_fit=True,
                                           model_path="temp_vis.pkl")

    # CORREÇÃO DE LABELS
    def correct_labels(y_pred, y_true):
        acc = accuracy_score(y_true, y_pred)
        if acc < 0.5:
            return 1 - y_pred
        return y_pred

    print("A corrigir labels...")
    pred_kmeans_final = correct_labels(pred_kmeans_64d, y_true)
    pred_gmm_final = correct_labels(pred_gmm_64d, y_true)
    pred_bgm_final = correct_labels(pred_bgm_64d, y_true)

    # ==============================================================================
    # PLOTAGEM ESTILO "POSTER CLEAN"
    # ==============================================================================
    df = pd.DataFrame(coords_2d, columns=['UMAP1', 'UMAP2'])
    colors_map = {0: '#2ca02c', 1: '#d62728'}

    # Configuração estética para posters (fontes maiores, linhas mais grossas)
    sns.set_style("white")
    sns.set_context("poster")  # Ideal para impressões grandes

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # Função auxiliar modificada para remover textos e adicionar letra interna
    def plot_sub(ax, data, hue, letter):
        sns.scatterplot(
            data=data, x='UMAP1', y='UMAP2', hue=hue,
            palette=colors_map, s=50, alpha=0.6, linewidth=0, ax=ax, legend=False
        )

        # 1. Remover labels dos eixos e os ticks (números)
        ax.set(xlabel='', ylabel='', xticks=[], yticks=[])

        # 2. Remover a box (borda) se quiseres TOTALMENTE limpo,
        # mas geralmente manter a borda ('on') é melhor para delimitar o espaço.
        # Se quiseres sem borda nenhuma, descomenta a linha abaixo:
        # ax.axis('off')

        # 3. Adicionar letra no canto superior esquerdo (dentro do plot)
        # x=0.03, y=0.97 posiciona relativo ao tamanho do eixo (0 a 1)
        ax.text(0.03, 0.95, letter, transform=ax.transAxes,
                fontsize=28, fontweight='bold', va='top', ha='left')

    # A) Ground Truth
    plot_sub(axes[0], df, y_true, 'A')

    # B) K-Means
    plot_sub(axes[1], df, pred_kmeans_final, 'B')

    # C) GMM
    plot_sub(axes[2], df, pred_gmm_final, 'C')

    # D) BGM
    plot_sub(axes[3], df, pred_bgm_final, 'D')

    # Ajustar espaço entre subplots para ficarem mais próximos (opcional)
    plt.subplots_adjust(wspace=0.05, hspace=0)

    # Legenda Global (Limpa)
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors_map[0], label='Clean',
               markersize=15),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors_map[1], label='Growth', markersize=15)
    ]

    # Colocar legenda em baixo
    fig.legend(handles=legend_elements, loc='lower center',
               bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=22)

    save_path = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/figure_4_poster.png'

    # bbox_inches='tight' é crucial aqui para cortar o espaço branco extra
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Gráfico guardado em: {save_path}")
    plt.show()



if __name__ == '__main__':
    generate_comparative_figure_visuals_paper()
    generate_comparative_figure_visuals_poster()