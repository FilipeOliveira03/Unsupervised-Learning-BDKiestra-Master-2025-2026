from clustering.elements.clustering.gmm import gmm_predictions
from clustering.elements.dimen_reduce.pca import pca_reduce_features
from clustering.elements.dimen_reduce.umap import umap_reduce_features
from clustering.utils.reduce_dim_feat import reduce_dim_features


def predictions_pca_gmm(features_extracted_val, features_extracted_test, n_components_pca):
    random_state = 42

    features_val = reduce_dim_features(features_extracted_val)
    features_test = reduce_dim_features(features_extracted_test)

    reduce_features_val = pca_reduce_features(features_val, n_components_pca, random_state)
    reduce_features_test = pca_reduce_features(features_test, n_components_pca, random_state)

    pred = gmm_predictions(reduce_features_val, reduce_features_test ,2 ,random_state)

    return pred, reduce_features_test
