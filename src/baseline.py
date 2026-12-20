"""Modèle de référence : TF-IDF + régression logistique.

Usage : python -m src.baseline
Sortie : models/baseline.joblib et reports/baseline_report.txt
"""
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.data import LABELS, charger_donnees
from src.metrics import sauver_matrice_confusion

RACINE = Path(__file__).resolve().parent.parent
MODELE = RACINE / "models" / "baseline.joblib"


def construire_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=2000, C=4.0)),
        ]
    )


def entrainer(splits: dict) -> Pipeline:
    pipe = construire_pipeline()
    pipe.fit(splits["train"]["text"], splits["train"]["label"])
    return pipe


def evaluer(pipe: Pipeline, df, nom: str):
    pred = pipe.predict(df["text"])
    f1 = f1_score(df["label"], pred, average="macro")
    rapport = classification_report(
        df["label"], pred, labels=list(range(len(LABELS))), target_names=LABELS, digits=3, zero_division=0
    )
    return f"== {nom} : F1 macro = {f1:.3f}\n{rapport}\n", pred


def main():
    splits = charger_donnees()
    pipe = entrainer(splits)

    texte_val, _ = evaluer(pipe, splits["validation"], "Validation")
    texte_test, pred_test = evaluer(pipe, splits["test"], "Test")

    (RACINE / "models").mkdir(exist_ok=True)
    (RACINE / "reports").mkdir(exist_ok=True)
    joblib.dump(pipe, MODELE)
    (RACINE / "reports" / "baseline_report.txt").write_text(texte_val + texte_test, encoding="utf-8")
    sauver_matrice_confusion(splits["test"]["label"], pred_test, RACINE / "reports" / "baseline_confusion.png",
                             titre="TF-IDF + régression logistique (test)")
    print(texte_val + texte_test)
    print(f"Modèle enregistré dans {MODELE}")


if __name__ == "__main__":
    main()
