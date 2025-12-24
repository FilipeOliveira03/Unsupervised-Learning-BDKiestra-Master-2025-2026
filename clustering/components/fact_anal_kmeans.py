from clustering.elements.clustering.kmeans import kmeans_predictions
from clustering.elements.dimen_reduce.tsne import fact_anal_reduce_features
from clustering.utils.reduce_dim_feat import reduce_dim_features


def predictions_fact_anal_kmeans(features_extracted_val, features_extracted_test, n_components, use_fit_predict, do_fit, model_path):

    random_state = 42

    if use_fit_predict:
        reduce_features_val = None
    else:
        features_val = reduce_dim_features(features_extracted_val)
        reduce_features_val = fact_anal_reduce_features(features_val, n_components, random_state)

    features_test = reduce_dim_features(features_extracted_test)
    reduce_features_test = fact_anal_reduce_features(features_test, n_components, random_state)

    pred = kmeans_predictions(reduce_features_val, reduce_features_test, 2, random_state,use_fit_predict, do_fit, model_path)

    return pred, reduce_features_test