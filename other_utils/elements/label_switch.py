# --- 1. NOVA FUNÇÃO AUXILIAR ---
import numpy as np
from sklearn.metrics import accuracy_score, classification_report


def get_best_clustering_metrics(y_true, y_pred, model_name="Model"):
    """
    Verifica se houve 'Label Switching' (troca de clusters) e corrige.
    Retorna as previsões corrigidas.
    """
    # Garante que y_pred é numpy array para poder fazer (1 - y_pred)
    y_pred = np.array(y_pred)

    # Cenário 1: Original
    acc_original = accuracy_score(y_true, y_pred)

    # Cenário 2: Invertido (0 vira 1, 1 vira 0)
    y_pred_inverted = 1 - y_pred
    acc_inverted = accuracy_score(y_true, y_pred_inverted)

    if acc_inverted > acc_original:
        best_y_pred = y_pred_inverted
        print(
            f"[{model_name}] AVISO: Labels invertidas detetadas. Corrigindo... (Acc: {acc_original:.2f} -> {acc_inverted:.2f})")
    else:
        best_y_pred = y_pred
        print(f"[{model_name}] Labels originais mantidas. (Acc: {acc_original:.2f})")

    # Imprime logo o report correto aqui
    print(classification_report(y_true, best_y_pred, target_names=['Clean', 'Growth'], digits=4))

    return best_y_pred