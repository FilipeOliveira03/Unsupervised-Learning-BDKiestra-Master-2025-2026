from sklearn.decomposition import TruncatedSVD

def svd_reduce_features(features, n_components, random_state):
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    reduced_feats = svd.fit_transform(features)

    return reduced_feats