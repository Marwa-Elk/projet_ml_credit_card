
# Prédiction du défaut de carte de crédit (Taïwan, 2005)

Projet du cours *Apprentissage supervisé* (M2), sujet libre.
Auteure : Marwa EL KHOUMRI 

## Question

À partir de l'historique de paiement et des caractéristiques de clients d'une banque, peut-on repérer ceux qui ne paieront pas le mois suivant, **mieux qu'une règle simple**, et pour quel coût d'erreur ?

**Cible (définition exacte):** La colonne `default payment next month` du fichier d'origine, renommée `default` dans le code : `1` si le client n'a pas payé sa mensualité du mois suivant la période observée (défaut), `0` sinon. Environ 22 % de défauts.

## Données

- **Source** : *Default of Credit Card Clients* Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
  Page : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients, données publiques

- **Article associé** : *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients* https://www.sciencedirect.com/science/article/abs/pii/S0957417407006719

- **Contenu** : 30 000 clients d'une banque taïwanaise, avril à septembre 2005 (23 variables).

- **Fichier brut non versionné.** Il n'est pas dans ce dépôt (voir `data/README.md` pour le récupérer et le contrôler).
  - nom : `data/default_of_credit_card_clients.xls`
  - md5 : `25a64500f543274fd6c9db905bfeb968`

## Organisation du dépôt

| Fichier                                    | Rôle                                                                                     |
|---                                         |---                                                                                       |
| `01_preprocessing.ipynb`                   | contrôle du fichier brut, nettoyage, variables construites, découpage train/test         |
| `02_references_regression_logistique.ipynb`| références triviales, régression logistique, seuil de décision selon le coût             |
| `03_arbres_forets_boosting.ipynb`          | arbre, forêt, boosting en validation croisée imbriqué, choix du modèle, gel des décisions|
| `04_evaluation_finale.ipynb`               | mesure sur le test, intervalles de confiance, groupes, analyse des erreurs               |
| `preprocessing.py`, `evaluation.py`, `models.py` | fonctions partagées (générées ou utilisées par les notebooks)                      |
| `results/`                                 | tableaux de résultats et `decisions_gelees.json` prises avnt d'ouvrir le test            |
| `figures/`                                 | figures utilisées dans le rapport                                                        |

à faire !

# 1. placer le fichier brut dans data/ puis vérifier son empreinte (voir data/README.md)

# 2. exécuter les notebooks DANS L'ORDRE
jupyter nbconvert --to notebook --execute --inplace 01_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_references_regression_logistique.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_arbres_forets_boosting.ipynb   (un peu long)
jupyter nbconvert --to notebook --execute --inplace 04_evaluation_finale.ipynb
```

On peut aussi ouvrir chaque notebook dans Jupyter et choisir *Run All*. L'ordre compte : le notebook 01 écrit `preprocessing.py` et les fichiers `data/train.csv` et `data/test.csv`, le 02 écrit `evaluation.py`, le 03 écrit `models.py` et `results/decisions_gelees.json`, que le 04 relit.
