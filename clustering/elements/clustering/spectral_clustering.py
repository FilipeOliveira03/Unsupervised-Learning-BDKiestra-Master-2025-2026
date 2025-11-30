from sklearn.cluster import SpectralClustering

def spect_clust_predictions(features, n_clusters):
    spec = SpectralClustering(n_clusters=n_clusters, affinity='rbf', gamma=1.0, random_state=42)
    labels = spec.fit_predict(features)

    return labels