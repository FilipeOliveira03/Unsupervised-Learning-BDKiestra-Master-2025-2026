from sklearn.cluster import KMeans

def kmeans_predictions(features_val, features_test, n_clusters, random_state):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    kmeans.fit(features_val)
    pred = kmeans.predict(features_test)

    return pred