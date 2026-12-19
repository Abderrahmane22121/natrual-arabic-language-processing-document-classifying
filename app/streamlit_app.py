"""
Application du projet : classification thematique de livres arabes.

Pages :
    - Accueil      : presentation du projet et chiffres du corpus
    - Corpus       : consulter les themes, les livres, leur texte et leurs statistiques
    - Resultats    : comparer les representations et les classifieurs
    - Tester       : predire le theme d'un texte arabe saisi

Lancement (depuis la racine du depot) :
    streamlit run app/streamlit_app.py
"""

import pickle
import random
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from nltk import FreqDist

sys.path.insert(0, str(Path(__file__).parent))
from pretraitement import preprocess  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
RAW_DIR = RACINE / 'data' / 'raw'
PROCESSED_DIR = RACINE / 'data' / 'processed'
CORPUS_DIR = RACINE / 'data' / 'corpuses'
MODELS_DIR = RACINE / 'data' / 'models'

st.set_page_config(page_title='Classification de livres arabes', layout='wide')

# Texte arabe affiche de droite a gauche
st.markdown("""
<style>
.arabe {direction: rtl; text-align: right; font-size: 1.15rem; line-height: 2;
        max-height: 450px; overflow-y: auto; padding: 1rem;
        border: 1px solid rgba(128,128,128,0.3); border-radius: 0.5rem;}
textarea {direction: rtl; text-align: right;}
</style>
""", unsafe_allow_html=True)


def afficher_arabe(texte):
    texte = texte.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br>')
    st.markdown(f'<div class="arabe">{texte}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chargement des donnees
# ---------------------------------------------------------------------------

def lire(path):
    file = open(path, 'r', encoding='utf-8')
    contenu = file.read()
    file.close()
    return contenu


def livres_du_theme(theme_dir):
    # <theme>_tokens.txt (tous les tokens du theme) n'est pas un livre
    return sorted(p for p in theme_dir.glob('*.txt') if p.stem != f'{theme_dir.name}_tokens')


@st.cache_data(show_spinner='Chargement du corpus...')
def charger_corpus():
    """Un livre par ligne : theme, titre, nombre de tokens, mots distincts, caracteres bruts."""
    lignes = []
    if not PROCESSED_DIR.exists():
        return pd.DataFrame(columns=['theme', 'livre', 'tokens', 'mots_distincts', 'caracteres'])
    for theme_dir in sorted(d for d in PROCESSED_DIR.iterdir() if d.is_dir()):
        for path in livres_du_theme(theme_dir):
            tokens = lire(path).split()
            raw = RAW_DIR / theme_dir.name / path.name
            lignes.append({
                'theme': theme_dir.name,
                'livre': path.stem,
                'tokens': len(tokens),
                'mots_distincts': len(set(tokens)),
                'caracteres': raw.stat().st_size if raw.exists() else 0,
            })
    return pd.DataFrame(lignes)


@st.cache_data
def tokens_livre(theme, livre):
    return lire(PROCESSED_DIR / theme / f'{livre}.txt').split()


@st.cache_data
def frequences_theme(theme):
    fd = FreqDist()
    for path in livres_du_theme(PROCESSED_DIR / theme):
        fd.update(lire(path).split())
    return fd


@st.cache_data
def charger_resultats():
    tables = []
    for path in sorted(CORPUS_DIR.glob('resultats_*.tsv')):
        table = pd.read_csv(path, sep='\t')
        table['fichier'] = path.name
        # resultats_<nom>_livres.tsv : evaluation par livre (vote des passages)
        table['niveau'] = 'livres' if path.stem.endswith('_livres') else 'passages'
        tables.append(table)
    # resultats des notebooks BoW, TF-IDF et anti-OOV (un seul CSV, classifieurs abreges)
    csv = RACINE / 'data' / 'results' / 'resultats.csv'
    if csv.exists():
        table = pd.read_csv(csv)
        table['classifieur'] = table['classifieur'].replace(NOMS_CLASSIFIEURS)
        table['representation'] = table['representation'].replace(NOMS_REPRESENTATIONS)
        table['fichier'] = csv.name
        table['niveau'] = 'passages'
        tables.append(table)
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


NOMS_CLASSIFIEURS = {'SVM': 'SVM', 'DT': 'Arbre de decision', 'RF': 'Foret aleatoire',
                     'KNN': 'KNN', 'LR': 'Regression logistique'}
NOMS_REPRESENTATIONS = {'BoG': 'BoW', 'tfidf': 'TF-IDF', 'tfidf_w2v': 'Anti-OOV (word2vec + TF-IDF)'}


def graphique_mots(fd, n=20, couleur='#4C78A8'):
    data = pd.DataFrame(fd.most_common(n), columns=['mot', 'frequence'])
    return alt.Chart(data).mark_bar(color=couleur).encode(
        x=alt.X('frequence:Q', title='Fréquence'),
        y=alt.Y('mot:N', sort='-x', title=None),
        tooltip=['mot', 'frequence'],
    ).properties(height=max(250, n * 22))


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_accueil():
    st.title('Classification thématique de livres arabes')
    st.markdown("""
Mini-projet NLP (Master 2 HPC, USTHB) : construction d'un corpus de livres arabes collectés sur
[safahat.org](https://www.safahat.org) (Fondation Hindawi) et comparaison de représentations textuelles
pour la classification par thème, d'après l'article de **Sabri, El Beggar et Kissi (2022)**,
*Comparative study of Arabic text classification using feature vectorization methods*.

**Représentations comparées** : comptage de mots (Bag of Words), TF-IDF, Word2Vec, et une
représentation proposée par le groupe pour réduire les mots hors vocabulaire (OOV).

**Classifieurs** : SVM, arbre de décision, forêt aléatoire, KNN, régression logistique.
""")
    corpus = charger_corpus()
    if corpus.empty:
        st.warning("Aucun livre prétraité trouvé dans `data/processed/`. Exécutez d'abord les notebooks de collecte et de prétraitement.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Thèmes', corpus['theme'].nunique())
    c2.metric('Livres', len(corpus))
    c3.metric('Tokens', f"{corpus['tokens'].sum():,}".replace(',', ' '))
    resultats = charger_resultats()
    c4.metric('Représentations évaluées', resultats['representation'].nunique() if not resultats.empty else 0)

    st.subheader('Livres et tokens par thème')
    par_theme = corpus.groupby('theme').agg(livres=('livre', 'count'), tokens=('tokens', 'sum')).reset_index()
    graph = alt.Chart(par_theme).mark_bar().encode(
        x=alt.X('theme:N', title='Thème', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('tokens:Q', title='Tokens'),
        color=alt.Color('theme:N', legend=None),
        tooltip=['theme', 'livres', 'tokens'],
    ).properties(height=320)
    st.altair_chart(graph, width='stretch')
    st.caption('Utilisez le menu à gauche pour consulter le corpus, les résultats, ou tester un texte.')


def page_corpus():
    st.title('Corpus')
    corpus = charger_corpus()
    if corpus.empty:
        st.warning("Aucun livre prétraité trouvé dans `data/processed/`.")
        return

    themes = sorted(corpus['theme'].unique())
    theme = st.selectbox('Thème', themes)
    livres_theme = corpus[corpus['theme'] == theme].sort_values('tokens', ascending=False)

    fd = frequences_theme(theme)
    tokens_theme = sum(fd.values())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Livres', len(livres_theme))
    c2.metric('Tokens', f'{tokens_theme:,}'.replace(',', ' '))
    c3.metric('Vocabulaire', f'{len(fd):,}'.replace(',', ' '))
    c4.metric('Richesse lexicale', f'{tokens_theme / max(1, len(fd)):.2f}',
              help="Nombre moyen d'utilisations de chaque mot (TP3)")

    onglet_livres, onglet_stats = st.tabs(['Livres', 'Statistiques du thème'])

    with onglet_livres:
        st.dataframe(
            livres_theme[['livre', 'tokens', 'mots_distincts']].rename(
                columns={'livre': 'Livre', 'tokens': 'Tokens', 'mots_distincts': 'Mots distincts'}),
            hide_index=True, width='stretch')

        livre = st.selectbox('Consulter un livre', livres_theme['livre'].tolist())
        tokens = tokens_livre(theme, livre)
        fd_livre = FreqDist(tokens)
        c1, c2, c3 = st.columns(3)
        c1.metric('Tokens', f'{len(tokens):,}'.replace(',', ' '))
        c2.metric('Mots distincts', f'{len(fd_livre):,}'.replace(',', ' '))
        c3.metric('Hapax', f'{len(fd_livre.hapaxes()):,}'.replace(',', ' '))

        brut, pretraite, mots = st.tabs(['Texte brut', 'Texte prétraité', 'Mots fréquents'])
        with brut:
            raw = RAW_DIR / theme / f'{livre}.txt'
            if raw.exists():
                texte = lire(raw)
                st.caption(f'{len(texte):,} caractères — extrait du début du livre'.replace(',', ' '))
                afficher_arabe(texte[:6000])
            else:
                st.info('Texte brut non disponible (data/raw).')
        with pretraite:
            st.caption('Après nettoyage, normalisation, tokenisation et suppression des mots-vides')
            afficher_arabe(' '.join(tokens[:1500]))
        with mots:
            st.altair_chart(graphique_mots(fd_livre, 20), width='stretch')

    with onglet_stats:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader('Mots les plus fréquents')
            n = st.slider('Nombre de mots', 10, 50, 25)
            st.altair_chart(graphique_mots(fd, n), width='stretch')
        with col2:
            st.subheader('Mots caractéristiques')
            st.caption("Mots fréquents dans ce thème mais rares dans les autres (rapport des fréquences relatives)")
            fd_tous = FreqDist()
            for t in themes:
                fd_tous.update(frequences_theme(t))
            total_tous = sum(fd_tous.values())
            scores = FreqDist({m: round((c / tokens_theme) / (fd_tous[m] / total_tous) * 100)
                               for m, c in fd.items() if c >= 30})
            if len(themes) > 1 and scores:
                st.altair_chart(graphique_mots(scores, n, couleur='#F58518').encode(
                    x=alt.X('frequence:Q', title='Score de spécificité')), width='stretch')
            else:
                st.info('Il faut au moins deux thèmes pour comparer.')


def page_resultats():
    st.title('Résultats')
    resultats = charger_resultats()
    if resultats.empty:
        st.warning("Aucun fichier `data/corpuses/resultats_*.tsv` trouvé. Exécutez les notebooks de représentation.")
        return

    metriques = {'f1': 'F1', 'accuracy': 'Accuracy', 'precision': 'Précision', 'rappel': 'Rappel'}
    metrique = st.radio('Mesure', list(metriques), format_func=metriques.get, horizontal=True)
    if resultats['niveau'].nunique() > 1:
        niveaux = {'passages': 'Par passage (documents de 1 000 tokens)', 'livres': 'Par livre (vote des passages)'}
        niveau = st.radio('Évaluation', list(niveaux), format_func=niveaux.get, horizontal=True)
        resultats = resultats[resultats['niveau'] == niveau]

    representations = sorted(resultats['representation'].unique())
    choix = st.multiselect('Représentations', representations, default=representations)
    data = resultats[resultats['representation'].isin(choix)]
    if data.empty:
        return

    st.subheader('Meilleur classifieur par représentation')
    meilleurs = data.loc[data.groupby('representation')[metrique].idxmax()]
    colonnes = st.columns(min(4, len(meilleurs)))
    for i, (_, ligne) in enumerate(meilleurs.iterrows()):
        with colonnes[i % len(colonnes)]:
            st.metric(ligne['representation'], f"{ligne[metrique]:.3f}")
            st.caption(ligne['classifieur'])

    st.subheader(f'{metriques[metrique]} par classifieur')
    graph = alt.Chart(data).mark_bar().encode(
        x=alt.X('classifieur:N', title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
        xOffset='representation:N',
        y=alt.Y(f'{metrique}:Q', title=metriques[metrique], scale=alt.Scale(domain=[0, 1])),
        color=alt.Color('representation:N', title='Représentation'),
        tooltip=['representation', 'classifieur', alt.Tooltip(f'{metrique}:Q', format='.3f')],
    ).properties(height=380)
    st.altair_chart(graph, width='stretch')

    st.subheader('Vue d\'ensemble')
    heatmap = alt.Chart(data).properties(height=55 * len(choix)).mark_rect().encode(
        x=alt.X('classifieur:N', title=None, axis=alt.Axis(labelAngle=0, labelLimit=200, orient='top')),
        y=alt.Y('representation:N', title=None, axis=alt.Axis(labelLimit=250)),
        color=alt.Color(f'{metrique}:Q', scale=alt.Scale(scheme='blues', domain=[0, 1]), title=metriques[metrique]),
        tooltip=['representation', 'classifieur', alt.Tooltip(f'{metrique}:Q', format='.3f')],
    )
    texte = heatmap.mark_text(fontSize=13).encode(
        text=alt.Text(f'{metrique}:Q', format='.2f'),
        color=alt.condition(f'datum.{metrique} > 0.6', alt.value('white'), alt.value('black')),
    )
    st.altair_chart(heatmap + texte, width='stretch')

    st.subheader('Tableau complet')
    st.dataframe(data.drop(columns=['fichier', 'niveau']).style.format({m: '{:.3f}' for m in metriques})
                 .highlight_max(subset=[metrique], color='#c6dbef'),
                 hide_index=True, width='stretch')
    st.caption("Chaque notebook de représentation enregistre ses résultats dans `data/corpuses/resultats_<nom>.tsv` "
               "(colonnes : representation, classifieur, accuracy, precision, rappel, f1). "
               "Un nouveau fichier apparaît ici automatiquement.")


# ---------------------------------------------------------------------------
# Page de test : Word2Vec (skip-gram) + regression logistique
# ---------------------------------------------------------------------------

TAILLE_DOC = 1000


def signature_corpus():
    return sorted(f'{p.parent.name}/{p.name}' for d in PROCESSED_DIR.iterdir() if d.is_dir() for p in livres_du_theme(d))


@st.cache_resource(show_spinner=False)
def charger_modele(signature):
    """Entraine (ou recharge) Word2Vec skip-gram + regression logistique sur tout le corpus."""
    from gensim.models import Word2Vec
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    chemin_w2v = MODELS_DIR / 'app_word2vec.model'
    chemin_clf = MODELS_DIR / 'app_classifieur.pkl'
    chemin_sig = MODELS_DIR / 'app_signature.txt'
    if chemin_w2v.exists() and chemin_clf.exists() and chemin_sig.exists() \
            and lire(chemin_sig) == '\n'.join(signature):
        w2v = Word2Vec.load(str(chemin_w2v))
        file = open(chemin_clf, 'rb')
        clf = pickle.load(file)
        file.close()
        return w2v, clf

    docs, labels = [], []
    for nom in signature:
        theme = nom.split('/')[0]
        tokens = lire(PROCESSED_DIR / nom).split()
        for i in range(0, len(tokens) - TAILLE_DOC // 2, TAILLE_DOC):
            docs.append(tokens[i:i + TAILLE_DOC])
            labels.append(theme)
    w2v = Word2Vec(sentences=docs, vector_size=100, window=5, min_count=5, epochs=20, sg=1, workers=4, seed=42)
    X = np.array([vecteur_document(doc, w2v) for doc in docs])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, labels)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    w2v.save(str(chemin_w2v))
    file = open(chemin_clf, 'wb')
    pickle.dump(clf, file)
    file.close()
    file = open(chemin_sig, 'w', encoding='utf-8')
    file.write('\n'.join(signature))
    file.close()
    return w2v, clf


def vecteur_document(doc, model):
    vecteurs = [model.wv[mot] for mot in doc if mot in model.wv]
    if not vecteurs:
        return np.zeros(model.vector_size)
    return np.mean(vecteurs, axis=0)


def page_tester():
    st.title('🔎 Tester un texte')
    st.markdown("Collez un texte arabe (un paragraphe ou plus) : l'application le prétraite comme le corpus, "
                "le représente avec **Word2Vec (skip-gram)** et prédit son thème avec une **régression logistique**.")
    signature = signature_corpus()
    if not signature:
        st.warning("Aucun livre prétraité trouvé dans `data/processed/`.")
        return

    with st.spinner('Préparation du modèle (la première fois, cela peut prendre quelques minutes)...'):
        w2v, clf = charger_modele(signature)

    if 'texte_test' not in st.session_state:
        st.session_state.texte_test = ''
    if st.button('Prendre un extrait au hasard dans le corpus'):
        nom = random.choice(signature)
        raw = RAW_DIR / f'{nom}'
        source = lire(raw) if raw.exists() else lire(PROCESSED_DIR / nom)
        debut = random.randint(0, max(0, len(source) - 3000))
        st.session_state.texte_test = source[debut:debut + 3000]
        st.session_state.source_test = nom
    texte = st.text_area('Texte', key='texte_test', height=220)
    if st.session_state.get('source_test') and texte:
        st.caption(f"Extrait de : {st.session_state.source_test.replace('/', ' — ').removesuffix('.txt')} "
                   "(ce livre fait partie des données d'entraînement du modèle de démonstration)")

    if not texte.strip():
        return
    tokens = preprocess(texte)
    if not tokens:
        st.error('Aucun mot arabe trouvé dans le texte.')
        return
    connus = [t for t in tokens if t in w2v.wv]
    probas = clf.predict_proba([vecteur_document(tokens, w2v)])[0]
    resultat = pd.DataFrame({'theme': clf.classes_, 'probabilite': probas}).sort_values('probabilite', ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Thème prédit ({resultat.iloc[0]['probabilite']:.0%})", resultat.iloc[0]['theme'])
    c2.metric('Tokens après prétraitement', len(tokens))
    c3.metric('Mots hors vocabulaire (OOV)', f'{1 - len(connus) / len(tokens):.0%}')

    graph = alt.Chart(resultat).mark_bar().encode(
        x=alt.X('probabilite:Q', title='Probabilité', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y('theme:N', sort='-x', title=None),
        color=alt.Color('theme:N', legend=None),
        tooltip=['theme', alt.Tooltip('probabilite:Q', format='.1%')],
    ).properties(height=55 * len(resultat))
    st.altair_chart(graph, width='stretch')

    with st.expander('Voir le texte prétraité et les mots hors vocabulaire'):
        st.markdown('**Tokens** (les mots inconnus du modèle sont barrés)')
        afficher = ' '.join(t if t in w2v.wv else f'<s>{t}</s>' for t in tokens[:800])
        st.markdown(f'<div class="arabe">{afficher}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------

PAGES = {
    'Accueil': page_accueil,
    'Corpus': page_corpus,
    'Résultats': page_resultats,
    'Tester un texte': page_tester,
}
choix = st.sidebar.radio('Navigation', list(PAGES))
st.sidebar.caption('Mini-projet NLP Master 2 HPC, USTHB 2026/2027')
PAGES[choix]()
