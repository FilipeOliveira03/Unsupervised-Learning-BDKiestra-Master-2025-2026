import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import plotly.express as px
import seaborn as sns

# def show_results(dim_redu_fit, predictions, image_names, type_graph, component):
#
#     df_plot = pd.DataFrame({
#         "PC1": dim_redu_fit[:, 0],
#         "PC2": dim_redu_fit[:, 1],
#         "cluster": predictions,
#         "image_name": image_names
#     })
#
#     if type_graph == 'scatter':
#         fig = px.scatter(
#             df_plot,
#             x="PC1",
#             y="PC2",
#             color="cluster",
#             hover_name="image_name",
#             title="(PCA 2D)"
#         )
#
#
#         fig.show()
#     elif type_graph == 'plot':
#         plt.figure(figsize=(8, 6))
#         scatter = plt.scatter(df_plot['PC1'], df_plot['PC2'], c=df_plot['cluster'], cmap='tab10')
#         plt.title("PCA 2D")
#         plt.xlabel("PC1")
#         plt.ylabel("PC2")
#
#         # adiciona legenda com os clusters
#         #legend = plt.legend(*scatter.legend_elements(), title="Legend")
#         #plt.gca().add_artist(legend)
#         path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
#         plt.savefig(path_save + f"plot_graph_save_{component}.png", dpi=300, bbox_inches='tight')
#         plt.show()


def show_results(dim_redu_fit, predictions, image_names, type_graph, component, name_clustering):

    # 1. Configuração Estética para Papers (fundo branco, fontes legíveis)
    sns.set_style("whitegrid")  # ou "ticks" para um look mais minimalista
    sns.set_context("paper", font_scale=1.4)  # Aumenta a fonte para ficar legível no PDF

    # Criar DataFrame para facilitar o plot com Seaborn
    # Assumindo que dim_redu_fit são as COORDENADAS já transformadas
    num_dimensions = dim_redu_fit.shape[1]
    col_names = [f'c{i + 1}' for i in range(num_dimensions)]

    # Cria o DataFrame sem dar erro de shape
    df = pd.DataFrame(dim_redu_fit, columns=col_names)
    df['Cluster'] = predictions

    # Definir paleta de cores distinta (bom para distinguir clusters)
    unique_clusters = len(np.unique(predictions))
    palette = sns.color_palette("tab10", unique_clusters)  # tab10, viridis, ou deep

    # --- PLOT 2D ---
    if type_graph == '2d':
        plt.figure(figsize=(10, 8), dpi=300)  # DPI 300 é standard para impressão

        # O scatter plot principal
        scatter = sns.scatterplot(
            data=df,
            x='c1',
            y='c2',
            hue='Cluster',
            palette=palette,
            s=70,  # Tamanho dos pontos
            alpha=0.8,  # Transparência para ver sobreposições
            edgecolor='w',  # Borda branca nos pontos para destaque
            linewidth=0.5
        )

        # Melhorar Eixos e Legenda
        plt.title(f'{name_clustering} with {unique_clusters} Clusters', fontweight='bold', pad=20)
        plt.xlabel(f'{name_clustering} Dimension 1')
        plt.ylabel(f'{name_clustering} Dimension 2')

        # Colocar a legenda fora do gráfico se houver muitos clusters
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Clusters', borderaxespad=0.)

        # Remover as bordas de cima e direita (estética clássica de papers)
        sns.despine()

        plt.tight_layout()

        path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
        plt.savefig(path_save + f"plot_graph_save_{name_clustering}_{component}.png", dpi=300, bbox_inches='tight')
        plt.show()


    elif type_graph == '3d':
        fig = plt.figure(figsize=(10, 8), dpi=300)
        ax = fig.add_subplot(111, projection='3d')

        # Matplotlib standard para 3D (Seaborn não suporta 3D nativamente bem)
        scatter = ax.scatter(
            df['c1'], df['c2'], df['c3'],
            c=df['Cluster'],
            cmap='tab10',
            s=50,
            alpha=0.8,
            edgecolors='w',
            linewidth=0.5
        )

        ax.set_xlabel(f'{component} 1')
        ax.set_ylabel(f'{component} 2')
        ax.set_zlabel(f'{component} 3')
        ax.set_title(f'Projeção 3D - {component}')

        # Legenda manual para 3D
        legend1 = ax.legend(*scatter.legend_elements(), loc="best", title="Clusters")
        ax.add_artist(legend1)

        plt.tight_layout()
        plt.show()