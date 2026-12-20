# Fonctions d'évaluation communes à tous les modèles 
# Principe : tous les modèles passent par la même validation croisée, avec les mêmes plis.

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score)

SEED = 42        # même graine que dans le preprocessing 01
C_FN = 5         # coût d'un défaut non détecté (on accorde le crédit, le client ne rembourse pas)
C_FP = 1         # coût d'un bon client refusé (manque à gagner) !!! c'est une HYPOTHÈSE de travail rapport 5 pour 1


def get_cv():
    '''Validation croisée stratifiée à 5 plis, toujours la même (graine fixe).'''
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


class RuleBaseline(ClassifierMixin, BaseEstimator):
    '''Référence métier : prédit « défaut » si la colonne vaut au moins min_value.
    Elle n'apprend rien (fit ne fait rien) : c'est une règle écrite à la main.'''

    def __init__(self, column='PAY_1', min_value=1):
        self.column = column            # colonne utilisée par la règle
        self.min_value = min_value      # seuil de la règle

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = (X[self.column] >= self.min_value).astype(float).to_numpy()   # 1 si la règle est vérifiée, sinon 0
        return np.column_stack([1 - p, p])                                # format scikit-learn : [P(classe 0), P(classe 1)]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def cv_predict(model, X, y):
    '''Probabilités de défaut hors-pli (OOF) : chaque client est prédit par un modèle qui ne l'a pas vu.'''
    y_arr = np.asarray(y)                                       
    oof = np.zeros(len(y_arr))                                  # vecteur à remplir, un emplacement par client
    for train_idx, val_idx in get_cv().split(X, y_arr):         # 5 découpages (indices d'entraînement / de validation)
        m = clone(model)                                        # modèle neuf à chaque pli (rien n'est conservé d'un pli à l'autre)
        m.fit(X.iloc[train_idx], y_arr[train_idx])              # entraînement sur 4 plis (préprocesseur compris)
        oof[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]   # probabilité de défaut sur le pli laissé de côté
    return oof


def mean_cost(y_true, y_pred, c_fn=C_FN, c_fp=C_FP):
    '''Coût moyen par client : (c_fn * défauts manqués + c_fp * bons clients refusés) / nombre de clients.'''
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = ((y_true == 1) & (y_pred == 0)).sum()                  # faux négatifs : défauts non détectés
    fp = ((y_true == 0) & (y_pred == 1)).sum()                  # faux positifs : bons clients refusés
    return (c_fn * fn + c_fp * fp) / len(y_true)


def fold_scores(y, oof, threshold=0.5):
    '''Métriques calculées pli par pli (donc avec dispersion) pour un seuil de décision donné.
    On réutilise les mêmes plis que cv_predict (le découpage stratifié ne dépend que de y).'''
    y_arr = np.asarray(y)
    rows = []
    for _, val_idx in get_cv().split(np.zeros(len(y_arr)), y_arr):
        yt, p = y_arr[val_idx], oof[val_idx]                    # vrais labels et probabilités de CE pli
        pred = (p >= threshold).astype(int)                     # décision : défaut si probabilité >= seuil
        rows.append({
            'accuracy': accuracy_score(yt, pred),
            'precision': precision_score(yt, pred, zero_division=0),   # zero_division=0 : si aucun défaut prédit, précision = 0
            'recall': recall_score(yt, pred),
            'f1': f1_score(yt, pred, zero_division=0),
            'pr_auc': average_precision_score(yt, p),           # ne dépend pas du seuil
            'roc_auc': roc_auc_score(yt, p),                    # ne dépend pas du seuil
            'cost': mean_cost(yt, pred)})
    return pd.DataFrame(rows)


def make_table(all_scores):
    '''all_scores : dictionnaire {nom du modèle: tableau pli par pli}. Retourne (moyennes, texte "moyenne ± écart-type").'''
    means = pd.DataFrame({name: s.mean() for name, s in all_scores.items()}).T
    stds = pd.DataFrame({name: s.std() for name, s in all_scores.items()}).T
    shown = means.round(3).astype(str) + ' ± ' + stds.round(3).astype(str)
    return means, shown


def best_threshold(y, p, c_fn=C_FN, c_fp=C_FP):
    '''Seuil qui minimise le coût moyen sur des probabilités OOF. Retourne (seuil, coût, grille, coûts).'''
    grid = np.linspace(0.01, 0.99, 99)                                                  # seuils testés : 0.01, 0.02, ..., 0.99
    costs = np.array([mean_cost(y, (p >= t).astype(int), c_fn, c_fp) for t in grid])    # coût moyen pour chaque seuil
    i = costs.argmin()                                                                  # indice du meilleur seuil
    return grid[i], costs[i], grid, costs
