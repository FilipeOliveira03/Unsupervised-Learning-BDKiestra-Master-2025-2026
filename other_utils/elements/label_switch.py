import numpy as np
from sklearn.metrics import accuracy_score, classification_report


def get_best_clustering_metrics(y_true, y_pred, model_name="Model"):

    y_pred = np.array(y_pred)


    acc_original = accuracy_score(y_true, y_pred)
    y_pred_inverted = 1 - y_pred
    acc_inverted = accuracy_score(y_true, y_pred_inverted)

    if acc_inverted > acc_original:
        best_y_pred = y_pred_inverted
        print(
            f"[{model_name}] WARNING: Inverted labels detected. Correcting... (Acc: {acc_original:.2f} -> {acc_inverted:.2f})")
    else:
        best_y_pred = y_pred
        print(f"[{model_name}] Original labels kept. (Acc: {acc_original:.2f})")

    print(classification_report(y_true, best_y_pred, target_names=['Clean', 'Growth'], digits=4))

    return best_y_pred