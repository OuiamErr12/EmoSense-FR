"""Démo Streamlit : streamlit run app.py"""
import html

import pandas as pd
import streamlit as st

from src.data import LABELS, LABELS_AFFICHES
from src.predict import Predicteur, modeles_disponibles

st.set_page_config(page_title="EmoSense-FR", page_icon="💬", layout="centered")
st.title("EmoSense-FR")
st.caption("Reconnaissance de l'émotion dominante dans un texte en français")

st.info(
    "Projet d'apprentissage. Le modèle a été entraîné sur des phrases générées artificiellement : "
    "il ne pose aucun diagnostic et ne remplace pas l'avis d'un professionnel de santé.",
    icon="ℹ️",
)

dispo = modeles_disponibles()
if not dispo:
    st.error("Aucun modèle trouvé. Lancez d'abord : python -m src.baseline")
    st.stop()

noms = {"baseline": "TF-IDF + régression logistique", "camembert": "CamemBERT fine-tuné"}
choix = st.radio("Modèle", dispo, format_func=noms.get, horizontal=True)


@st.cache_resource
def charger(nom):
    return Predicteur(nom)


predicteur = charger(choix)

exemples = [
    "Je n'arrive pas à croire qu'il m'ait encore menti, j'en ai assez.",
    "J'ai enfin reçu ma lettre d'admission, je suis aux anges !",
    "Depuis son départ, la maison me semble tellement vide.",
    "J'ai entendu des pas dans le couloir alors que je suis seule.",
]
exemple = st.selectbox("Exemples", ["(écrire mon propre texte)"] + exemples)
texte = st.text_area("Texte", value="" if exemple.startswith("(") else exemple, height=110)

if st.button("Analyser", type="primary") and texte.strip():
    probas, mots = predicteur.expliquer(texte.strip())
    classe = LABELS[int(probas.argmax())]
    st.subheader(f"Émotion dominante : {LABELS_AFFICHES[classe]} ({probas.max():.0%})")

    df = pd.DataFrame({"Émotion": [LABELS_AFFICHES[l] for l in LABELS], "Probabilité": probas})
    st.bar_chart(df.set_index("Émotion"), horizontal=True)

    st.markdown("**Mots qui ont le plus pesé** (plus le fond est foncé, plus le mot a compté)")
    maxi = max((abs(v) for _, v in mots), default=0) or 1
    morceaux = []
    for mot, v in mots:
        alpha = max(v, 0) / maxi
        morceaux.append(
            f'<span style="background: rgba(31,119,180,{alpha:.2f}); padding: 2px 3px; '
            f'border-radius: 3px">{html.escape(mot)}</span>'
        )
    st.markdown(" ".join(morceaux), unsafe_allow_html=True)
