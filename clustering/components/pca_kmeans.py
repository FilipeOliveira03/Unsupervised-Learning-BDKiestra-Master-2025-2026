from clustering.elements.clustering.kmeans import kmeans_predictions
from clustering.elements.dimen_reduce.pca import pca_reduce_features
from clustering.utils.reduce_dim_feat import reduce_dim_features


def predictions_pca_kmeans(features_extracted, n_components_pca):
    random_state = 42

    features = reduce_dim_features(features_extracted)

    reduce_features = pca_reduce_features(features, n_components_pca, random_state)

    pred = kmeans_predictions(reduce_features,2 ,random_state)

    return pred, reduce_features