import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import plotly.express as px
import seaborn as sns


def show_results(dim_redu_fit, predictions, image_names, type_graph, component, name_clustering):

    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.4)  #


    num_dimensions = dim_redu_fit.shape[1]
    col_names = [f'c{i + 1}' for i in range(num_dimensions)]

    df = pd.DataFrame(dim_redu_fit, columns=col_names)
    df['Cluster'] = predictions

    unique_clusters = len(np.unique(predictions))
    palette = sns.color_palette("tab10", unique_clusters)

    # --- PLOT 2D ---
    if type_graph == '2d':
        plt.figure(figsize=(10, 8), dpi=300)

        scatter = sns.scatterplot(
            data=df,
            x='c1',
            y='c2',
            hue='Cluster',
            palette=palette,
            s=70,
            alpha=0.8,
            edgecolor='w',
            linewidth=0.5
        )

        plt.title(f'{name_clustering} with {unique_clusters} Clusters', fontweight='bold', pad=20)
        plt.xlabel(f'{name_clustering} Dimension 1')
        plt.ylabel(f'{name_clustering} Dimension 2')

        # Colocar a legenda fora do gráfico se houver muitos clusters
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Clusters', borderaxespad=0.)

        sns.despine()

        plt.tight_layout()

        path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
        plt.savefig(path_save + f"plot_graph_save_{name_clustering}_{component}.png", dpi=300, bbox_inches='tight')
        plt.show()


    elif type_graph == '3d':
        fig = plt.figure(figsize=(10, 8), dpi=300)
        ax = fig.add_subplot(111, projection='3d')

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

        legend1 = ax.legend(*scatter.legend_elements(), loc="best", title="Clusters")
        ax.add_artist(legend1)

        plt.tight_layout()
        plt.show()