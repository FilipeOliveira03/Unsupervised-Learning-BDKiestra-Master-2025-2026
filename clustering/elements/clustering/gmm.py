import os

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split


def gmm_predictions(features_val, features_test, n_components, random_state, use_fit_predict, do_fit, model_path):
    gmm = GaussianMixture(n_components=n_components, random_state=random_state, reg_covar=1e-4)

    if features_val is not None:
        features_val = features_val.astype(np.float64)

    features_test = features_test.astype(np.float64)
    if use_fit_predict:
        labels = gmm.fit_predict(features_test)
    else:
        if do_fit:
            print('Creating model...')
            gmm.fit(features_val)

            directory = os.path.dirname(model_path)

            if directory:
                os.makedirs(directory, exist_ok=True)
            # -------------------------------------------------------

            joblib.dump(gmm, model_path)
            print(f"Model saved to {model_path}")

        print(f'Loading model from {model_path}')

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Erro: O ficheiro '{model_path}' não existe. Defina do_fit=True para o criar primeiro.")

        gmm = joblib.load(model_path)
        labels = gmm.predict(features_test)

    return labels
