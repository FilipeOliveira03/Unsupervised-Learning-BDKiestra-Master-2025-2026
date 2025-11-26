from sklearn.cluster import SpectralClustering

def spect_clust_predictions(features, min_cluster_size):
    spec = SpectralClustering(n_clusters=min_cluster_size, affinity='rbf', gamma=1.0, random_state=42)
    labels = spec.fit_predict(features)

    return labels