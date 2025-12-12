from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split


def gmm_predictions(featutes_val, featutes_test, n_components, random_state):
    gmm = GaussianMixture(n_components=n_components, random_state=random_state)
    gmm.fit(featutes_val)
    pred = gmm.predict(featutes_test)

    return pred
