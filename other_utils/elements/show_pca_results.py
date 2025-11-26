import pandas as pd
from matplotlib import pyplot as plt
import plotly.express as px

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