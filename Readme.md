# Classification thématique des livres en arabe

Mini-projet NLP, Master 2 HPC, USTHB 2026/2027. Corpus de livres arabes collectés sur
[Safahat (Fondation Hindawi)](https://www.safahat.org), quatre représentations textuelles
(BoW, TF-IDF, Word2Vec, Word2Vec pondéré par TF-IDF) évaluées avec cinq classifieurs
(SVM, arbre de décision, forêt aléatoire, KNN, régression logistique), et une application Streamlit.

## Organisation

```text
data/
  raw/<theme>/<livre>.txt        corpus brut (collecté par explore_website.ipynb)
  processed/<theme>/<livre>.txt  texte prétraité (généré, non suivi par Git)
  corpuses/                      vecteurs et résultats Word2Vec (générés)
  results/                       résultats BoW, TF-IDF, anti-OOV (générés)
notebooks/
  explore_website.ipynb          collecte automatique
  text_preprocessing.ipynb       nettoyage, tokenisation, mots vides, racinisation
  BoG/                           Bag of Words : représentation + classification
  TfIdf/                         TF-IDF : représentation + classification
  w2v/                           Word2Vec : représentation + classification
  new_representation/            Word2Vec pondéré par TF-IDF : représentation + classification
app/
  streamlit_app.py               application (corpus, résultats, test d'un texte)
  pretraitement.py               mêmes fonctions de prétraitement que le notebook
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

## Exécution

1. `notebooks/explore_website.ipynb` (seulement pour recollecter le corpus : `data/raw/` est déjà dans le dépôt)
2. `notebooks/text_preprocessing.ipynb`
3. Pour chaque dossier `BoG/`, `TfIdf/`, `w2v/`, `new_representation/` : le notebook `*_representation.ipynb`, puis `*_classification.ipynb`
4. L'application, depuis la racine du dépôt :

```bash
streamlit run app/streamlit_app.py
```

## Équipe

| Étudiant(e) | Représentation |
|---|---|
| RABEHI Sarra | Bag of Words |
| BOUKHET Nadhir | TF-IDF |
| BELAL Riham | Word2Vec |
| BOUZAYA Abderrahmane | Word2Vec pondéré par TF-IDF |
