from sklearn.mixture import BayesianGaussianMixture

def bgm_predictions(features_val, features_test, n_clusters, random_state):
    bgm = BayesianGaussianMixture(n_components=n_clusters, weight_concentration_prior=1e-3, random_state=random_state)
    bgm.fit(features_val)
    labels = bgm.predict(features_test)

    return labels