from sklearn.cluster._hdbscan import hdbscan

def hdscan_predictions(features):
    hdscan = hdbscan.HDBSCAN(min_cluster_size=20,min_samples=10, metric='euclidean')
    labels = hdscan.fit_predict(features)

    return labels