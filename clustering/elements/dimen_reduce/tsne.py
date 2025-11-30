from sklearn.manifold import TSNE

def tsne_reduce_features(features, n_components, random_state):
    tsne = TSNE(n_components=n_components, random_state=random_state)
    reduced_feats = tsne.fit_transform(features)

    return reduced_feats