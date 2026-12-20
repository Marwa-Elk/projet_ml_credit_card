# Données

Le fichier brut n'est **pas versionné** (il est dans `.gitignore`). Pour le récupérer :

1. Ouvrir https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
2. Télécharger le fichier `default of credit card clients.xls` (environ 5,3 Mo).
3. Le placer dans ce dossier sous le nom `default_of_credit_card_clients.xls`.

## Contrôle d'intégrité

md5 attendu : `25a64500f543274fd6c9db905bfeb968`

```bash
md5sum data/default_of_credit_card_clients.xls            # Linux
md5 data/default_of_credit_card_clients.xls               # macOS
certutil -hashfile data\default_of_credit_card_clients.xls MD5   # Windows
```

ou, dans tous les cas :

```python
import hashlib, pathlib
print(hashlib.md5(pathlib.Path("data/default_of_credit_card_clients.xls").read_bytes()).hexdigest())
```

Le notebook `01_preprocessing.ipynb` recalcule cette empreinte et la compare à celle ci-dessus.

## Fichiers générés (non versionnés, sauf `meta.json`)

- `train.csv` (24 000 lignes) et `test.csv` (6 000 lignes) : écrits par le notebook 01.
- `meta.json` : graine, taille du test, nombre de lignes et md5 du fichier brut.

Source : Yeh, I-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
