from clustering.elements.clustering.gmm import gmm_predictions
from clustering.elements.clustering.hdbscan import hdscan_predictions
from clustering.elements.dimen_reduce.umap import umap_reduce_features
from clustering.utils.reduce_dim_feat import reduce_dim_features


def predictions_umap_hdscan(features_extracted, n_components):
    random_state = 42

    features = reduce_dim_features(features_extracted)

    reduce_features = umap_reduce_features(features, n_components, random_state)

    pred = hdscan_predictions(reduce_features)

    return pred, reduce_features