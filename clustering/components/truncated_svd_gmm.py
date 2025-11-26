from clustering.elements.clustering.gmm import gmm_predictions
from clustering.elements.dimen_reduce.truncated_svd import svd_reduce_features
from clustering.utils.reduce_dim_feat import reduce_dim_features


def predictions_truncated_svd_gmm(features_extracted, n_components):
    random_state = 42

    features = reduce_dim_features(features_extracted)

    reduce_features = svd_reduce_features(features, n_components, random_state)

    pred = gmm_predictions(reduce_features,2 ,random_state)

    return pred, reduce_features