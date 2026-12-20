"""Prédiction et explication pour un texte.

Deux modèles possibles :
- "baseline"  : TF-IDF + régression logistique (models/baseline.joblib)
- "camembert" : CamemBERT fine-tuné (models/camembert/)

L'explication se fait par occlusion : on retire chaque mot un par un et on
regarde de combien baisse la probabilité de l'émotion prédite. Un mot dont le
retrait fait beaucoup baisser cette probabilité a beaucoup compté.
"""
import re
from pathlib import Path

import numpy as np

from src.data import LABELS

RACINE = Path(__file__).resolve().parent.parent
MOT = re.compile(r"\w+(?:['’]\w+)?|[^\w\s]", re.UNICODE)


class Predicteur:
    def __init__(self, nom: str = "baseline"):
        self.nom = nom
        if nom == "baseline":
            import joblib

            self.pipe = joblib.load(RACINE / "models" / "baseline.joblib")
        elif nom == "camembert":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            dossier = RACINE / "models" / "camembert"
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(dossier)
            self.model = AutoModelForSequenceClassification.from_pretrained(dossier).eval()
        else:
            raise ValueError(f"Modèle inconnu : {nom}")

    def probabilites(self, textes: list) -> np.ndarray:
        """Renvoie un tableau (n_textes, 7) de probabilités dans l'ordre de LABELS."""
        if self.nom == "baseline":
            proba = self.pipe.predict_proba(textes)
            # on remet les colonnes dans l'ordre de LABELS au cas où une classe manque
            sortie = np.zeros((len(textes), len(LABELS)))
            for j, c in enumerate(self.pipe.classes_):
                sortie[:, int(c)] = proba[:, j]
            return sortie
        with self.torch.no_grad():
            enc = self.tokenizer(textes, padding=True, truncation=True, max_length=64, return_tensors="pt")
            logits = self.model(**enc).logits
            return self.torch.softmax(logits, dim=-1).numpy()

    def expliquer(self, texte: str):
        """Renvoie (probas, liste de (mot, importance)) pour l'émotion prédite."""
        tokens = MOT.findall(texte)
        probas = self.probabilites([texte])[0]
        classe = int(np.argmax(probas))
        mots = [i for i, t in enumerate(tokens) if re.match(r"\w", t)]
        if len(mots) <= 1:
            return probas, [(t, 0.0) for t in tokens]

        variantes = [" ".join(t for k, t in enumerate(tokens) if k != i) for i in mots]
        p_sans = self.probabilites(variantes)[:, classe]
        importance = dict(zip(mots, probas[classe] - p_sans))
        return probas, [(t, float(importance.get(i, 0.0))) for i, t in enumerate(tokens)]


def modeles_disponibles() -> list:
    dispo = []
    if (RACINE / "models" / "baseline.joblib").exists():
        dispo.append("baseline")
    if (RACINE / "models" / "camembert" / "config.json").exists():
        dispo.append("camembert")
    return dispo
