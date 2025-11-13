from sklearn.decomposition import PCA

def pca_reduce_features(features, n_components, random_state):
    pca = PCA(n_components=n_components, random_state=random_state)
    reduced_feats = pca.fit_transform(features)

    return reduced_feats