import umap

def umap_reduce_features(features, n_components, random_state):
    umap_feat = umap.UMAP(n_components=n_components, random_state=random_state)
    reduced_feats = umap_feat.fit_transform(features)

    return reduced_feats

