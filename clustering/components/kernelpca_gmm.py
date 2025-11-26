from clustering.elements.clustering.gmm import gmm_predictions
from clustering.elements.dimen_reduce.kernel_pca import reduce_kernel_pca
from clustering.utils.reduce_dim_feat import reduce_dim_features


def predictions_kernelpca_gmm(features_extracted, n_components):
    random_state = 42

    features = reduce_dim_features(features_extracted)

    reduce_features = reduce_kernel_pca(features, n_components)

    pred = gmm_predictions(reduce_features,2 ,random_state)

    return pred, reduce_features