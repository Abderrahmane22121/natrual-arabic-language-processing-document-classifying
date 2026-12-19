"""
Fonctions de pretraitement utilisees par l'application.

Ce sont les memes fonctions que dans notebooks/text_preprocessing.ipynb, pour
qu'un texte saisi dans l'application soit traite exactement comme le corpus.
"""

import re

import nltk

TOKENIZER = nltk.RegexpTokenizer(r'[\u0621-\u064A]+')


def nettoyer_texte(texte):
    texte = re.sub(r'https?://\S+|www\.\S+|\S+@\S+', ' ', texte)
    texte = re.sub(r'[\u064B-\u065F\u0670\u06D6-\u06ED]', '', texte)   # diacritiques
    texte = re.sub(r'\u0640', '', texte)                                # tatweel
    texte = re.sub(r'[إأآٱ]', 'ا', texte)
    texte = re.sub(r'ى', 'ي', texte)
    texte = re.sub(r'ة', 'ه', texte)
    texte = re.sub(r'[^\u0621-\u064A\s]', ' ', texte)                  # garder les lettres arabes
    texte = re.sub(r'\s+', ' ', texte)
    return texte.strip()


def charger_mots_vides():
    try:
        mots = nltk.corpus.stopwords.words('arabic')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        mots = nltk.corpus.stopwords.words('arabic')
    mots_vides = set(nettoyer_texte(mot) for mot in mots)
    mots_vides.discard('')
    return mots_vides


MOTS_VIDES = charger_mots_vides()


def est_mot_vide(token):
    return token in MOTS_VIDES or (token[0] == 'و' and token[1:] in MOTS_VIDES)


def preprocess(texte):
    tokens = TOKENIZER.tokenize(nettoyer_texte(texte))
    return [t for t in tokens if len(t) > 1 and not est_mot_vide(t)]
