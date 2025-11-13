from sklearn.mixture import GaussianMixture


def gmm_predictions(featutes, n_components, random_state):
    gmm = GaussianMixture(n_components=n_components, random_state=random_state)
    pred = gmm.fit_predict(featutes)

    return pred