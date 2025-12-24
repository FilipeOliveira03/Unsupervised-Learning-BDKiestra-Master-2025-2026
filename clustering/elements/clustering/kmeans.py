from sklearn.cluster import KMeans
import os
import joblib


def kmeans_predictions(features_val, features_test, n_clusters, random_state, use_fit_predict, do_fit, model_path):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)

    if use_fit_predict:
        labels = kmeans.fit_predict(features_test)
    else:
        if do_fit:
            print('Creating model...')
            kmeans.fit(features_val)

            directory = os.path.dirname(model_path)

            if directory:
                os.makedirs(directory, exist_ok=True)
            # -------------------------------------------------------

            joblib.dump(kmeans, model_path)
            print(f"Model saved to {model_path}")

        print(f'Loading model from {model_path}')

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Erro: O ficheiro '{model_path}' não existe. Defina do_fit=True para o criar primeiro.")

        kmeans = joblib.load(model_path)
        labels = kmeans.predict(features_test)

    return labels