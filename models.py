# Les 4 familles de modèles du projet, chacune avec son préprocesseur et sa grille d'hyperparamètres.
# un seul endroit où les modèles sont définis.

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from preprocessing import make_numeric, ENGINEERED, CAT_COLS   # listes de colonnes du bloc 1

SEED = 42
SENSITIVE = ['SEX', 'AGE', 'MARRIAGE']      # attributs sensibles 


def make_preprocessor(scale, with_engineered=True, drop=()):
    '''Même préprocesseur que build_preprocessor (bloc 1), avec deux options en plus :
    with_engineered=False retire les 5 variables construites ; drop = colonnes à retirer.'''
    num = [c for c in make_numeric(scale) if (with_engineered or c not in ENGINEERED) and c not in drop]   # colonnes numériques retenues
    cat = [c for c in CAT_COLS if c not in drop]                                                             # colonnes catégorielles retenues
    cat_enc = OneHotEncoder(drop='first' if scale else None,     # modèle linéaire : on retire une modalité (colinéarité) ; arbres : non
                            handle_unknown='ignore', sparse_output=False)
    num_tr = StandardScaler() if scale else 'passthrough'        # standardisation seulement pour le modèle linéaire
    return ColumnTransformer([('cat', cat_enc, cat), ('num', num_tr, num)],
                             remainder='drop', verbose_feature_names_out=False).set_output(transform='pandas')


def make_model(name, **prep_kwargs):
    '''Retourne (pipeline non entraîné, grille d'hyperparamètres) pour la famille demandée.
    name : 'lr' (régression logistique), 'tree' (arbre), 'rf' (forêt aléatoire), 'hgb' (boosting).'''
    if name == 'lr':
        scale = True                                             # le modèle linéaire a besoin de variables standardisées
        clf = LogisticRegression(class_weight='balanced', max_iter=1000)
        grid = {'clf__C': [1e-4, 1e-3, 1e-2, 1e-1, 1]}
    elif name == 'tree':
        scale = False                                            # un arbre n'a pas besoin de standardisation
        clf = DecisionTreeClassifier(class_weight='balanced', random_state=SEED)
        grid = {'clf__max_depth': [4, 6, 8, 10, 12],             # profondeur max : contrôle la complexité
                'clf__min_samples_leaf': [50, 100, 200]}         # taille minimale d'une feuille : évite d'apprendre du bruit
    elif name == 'rf':
        scale = False
        clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=SEED)
        grid = {'clf__max_depth': [5, 8, 12],
                'clf__min_samples_leaf': [3, 5, 10, 30]}
    elif name == 'hgb':
        scale = False
        clf = HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                                             early_stopping=True,    # arrête d'ajouter des arbres quand la perte ne baisse plus
                                             random_state=SEED)
        grid = {'clf__learning_rate': [0.05, 0.1, 0.2],
                'clf__max_depth': [3, 5, 8],
                'clf__min_samples_leaf': [20, 100]}
    else:
        raise ValueError(name)
    pipe = Pipeline([('prep', make_preprocessor(scale, **prep_kwargs)), ('clf', clf)])
    return pipe, grid


def get_inner_cv():
    '''Boucle interne de la validation imbriquée : 3 plis (assez pour choisir, moins coûteux).'''
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


def make_search(name, cv=None, **prep_kwargs):
    '''Le modèle + sa recherche d'hyperparamètres, dans un seul objet (il a fit / predict_proba).'''
    pipe, grid = make_model(name, **prep_kwargs)
    return GridSearchCV(pipe, grid, scoring='average_precision',     # on règle le classement des clients (PR-AUC), indépendant du seuil
                        cv=cv if cv is not None else get_inner_cv(), n_jobs=-1)
