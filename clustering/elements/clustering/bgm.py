import joblib
from sklearn.mixture import BayesianGaussianMixture

import os
import joblib
from sklearn.mixture import BayesianGaussianMixture


def bgm_predictions(features_val, features_test, n_clusters, random_state, use_fit_predict, do_fit, model_path):
    bgm = BayesianGaussianMixture(n_components=n_clusters, weight_concentration_prior=1e-3, random_state=random_state)

    if use_fit_predict:
        labels = bgm.fit_predict(features_test)
    else:
        if do_fit:
            print('Creating model...')
            bgm.fit(features_val)

            directory = os.path.dirname(model_path)

            if directory:
                os.makedirs(directory, exist_ok=True)
            # -------------------------------------------------------

            joblib.dump(bgm, model_path)
            print(f"Model saved to {model_path}")

        print(f'Loading model from {model_path}')

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Erro: O ficheiro '{model_path}' não existe. Defina do_fit=True para o criar primeiro.")

        bgm = joblib.load(model_path)
        labels = bgm.predict(features_test)

    return labels