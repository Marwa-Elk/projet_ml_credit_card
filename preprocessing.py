
# Ce fichier est généré par le notebook 01_preprocessing. Il contient uniquement des fonctions qui ne dépendent d'aucune statistique
# du jeu de données (pas de fuite possible).

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Listes de colonnes (une seule définition, réutilisée partout)

PAY_COLS = ['PAY_1', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']  # retards sur 6 mois
BILL_COLS = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']  # factures
PAYAMT_COLS = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']  # paiements effectués

CAT_COLS = ['EDUCATION', 'MARRIAGE']  # variables catégorielles à encoder
ENGINEERED = ['util_ratio', 'pay_ratio', 'max_delay', 'nb_months_late', 'avg_delay']


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    '''Ajoute 5 nouvelles variables calculées ligne par ligne.'''

    X = X.copy()  # On travaille sur une copie pour ne pas modifier le tableau original.

    mean_bill = X[BILL_COLS].mean(axis=1) # Utilisation de la limite de crédit
    X['util_ratio'] = mean_bill / X['LIMIT_BAL']


    total_due = X[BILL_COLS].clip(lower=0).sum(axis=1) # Proportion des montants remboursés
    total_paid = X[PAYAMT_COLS].sum(axis=1)

    ratio = total_paid / total_due.replace(0, np.nan)
    X['pay_ratio'] = ratio.fillna(1).clip(0, 1)

    # Analyse des retards de paiement
    X['max_delay'] = X[PAY_COLS].max(axis=1)
    X['nb_months_late'] = (X[PAY_COLS] >= 1).sum(axis=1)
    X['avg_delay'] = X[PAY_COLS].clip(lower=0).mean(axis=1)

    return X


def make_numeric(scale):
    '''Liste des colonnes numériques = toutes sauf les catégorielles.'''

    numeric_cols = (
        ['LIMIT_BAL', 'SEX', 'AGE']
        + PAY_COLS
        + BILL_COLS
        + PAYAMT_COLS
        + ENGINEERED
    )

    return numeric_cols


def build_preprocessor(scale: bool) -> ColumnTransformer: #retourne transformateur non ajusté 

    # Encodage des variables catégorielles
    cat = OneHotEncoder(
        drop='first' if scale else None,
        handle_unknown='ignore',
        sparse_output=False
    )

    # Standardisation des variables numériques si nécessaire
    if scale:
        num_transform = StandardScaler()
    else:
        num_transform = 'passthrough'

    # Application des transformations aux bonnes colonnes
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', cat, CAT_COLS),
            ('num', num_transform, make_numeric(scale))
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )

    return preprocessor.set_output(transform='pandas')
