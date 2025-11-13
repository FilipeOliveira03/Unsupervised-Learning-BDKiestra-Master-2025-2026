from sklearn.cluster import KMeans

def kmeans_predictions(features, n_clusters, random_state):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    pred = kmeans.fit_predict(features)

    return pred