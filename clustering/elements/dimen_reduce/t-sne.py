from sklearn.manifold import TSNE

def tsne_reduce_features(features, n_components, random_state):
    #Could be necessary to change the perplexity and lr
    tsne = TSNE(n_components=n_components, perplexity=30, learning_rate=200, random_state=random_state)
    reduced_feats = tsne.fit_transform(features)

    return reduced_feats