"""Chargement du jeu de données French-emotion (JusteLeo/French-emotion, licence MIT).

14 000 phrases en français, 7 émotions, déjà découpées en train / validation / test.
Les phrases ont été générées par un LLM : les résultats ne disent rien de la
performance sur de vrais textes (journaux intimes, messages de patients...).
"""
from pathlib import Path

import pandas as pd

LABELS = ["colere", "degout", "joie", "neutre", "peur", "surprise", "tristesse"]
LABELS_AFFICHES = {
    "colere": "Colère",
    "degout": "Dégoût",
    "joie": "Joie",
    "neutre": "Neutre",
    "peur": "Peur",
    "surprise": "Surprise",
    "tristesse": "Tristesse",
}
HF_DATASET = "JusteLeo/French-emotion"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _depuis_hugging_face() -> dict:
    from datasets import ClassLabel, Features, Value, load_dataset

    features = Features({"text": Value("string"), "label": ClassLabel(names=LABELS)})
    ds = load_dataset(HF_DATASET, features=features)
    return {split: ds[split].to_pandas() for split in ("train", "validation", "test")}


def charger_donnees(data_dir: Path = DATA_DIR) -> dict:
    """Renvoie {"train": df, "validation": df, "test": df} avec les colonnes text et label (int).

    Si data/train.csv, data/validation.csv et data/test.csv existent, on les lit.
    Sinon on télécharge depuis Hugging Face et on garde une copie locale.
    """
    fichiers = {s: Path(data_dir) / f"{s}.csv" for s in ("train", "validation", "test")}
    if all(f.exists() for f in fichiers.values()):
        splits = {s: pd.read_csv(f) for s, f in fichiers.items()}
    else:
        splits = _depuis_hugging_face()
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        for s, df in splits.items():
            df.to_csv(fichiers[s], index=False)

    for s, df in splits.items():
        if not pd.api.types.is_integer_dtype(df["label"]):  # étiquettes texte -> entiers
            df["label"] = df["label"].map(LABELS.index).astype(int)
        df["text"] = df["text"].astype(str)
        splits[s] = df[["text", "label"]].reset_index(drop=True)
    return splits
