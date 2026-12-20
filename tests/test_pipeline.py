"""Tests rapides sans téléchargement : python -m pytest"""
import pandas as pd

from src import baseline
from src.data import LABELS

PHRASES = {
    0: ["je suis furieux contre lui", "ça m'énerve vraiment", "j'en ai marre de ses mensonges"],
    1: ["c'est répugnant", "cette odeur me dégoûte", "quelle horreur ce plat sale"],
    2: ["je suis tellement heureuse", "quelle bonne nouvelle", "je suis aux anges"],
    3: ["le bus part à huit heures", "la réunion est mardi", "il pleut aujourd'hui"],
    4: ["j'ai peur du noir", "je tremble de terreur", "j'ai entendu un bruit inquiétant"],
    5: ["je ne m'y attendais pas", "quelle surprise", "incroyable je n'en reviens pas"],
    6: ["je me sens si seule", "il me manque tellement", "je suis triste depuis son départ"],
}


def faux_splits():
    lignes = [(t, l) for l, ts in PHRASES.items() for t in ts] * 3
    df = pd.DataFrame(lignes, columns=["text", "label"])
    return {"train": df, "validation": df, "test": df}


def test_baseline_apprend_les_7_classes():
    pipe = baseline.entrainer(faux_splits())
    assert len(pipe.classes_) == len(LABELS)
    assert pipe.predict(["je suis tellement heureuse"])[0] == 2


def test_explication(tmp_path, monkeypatch):
    import joblib

    from src import predict

    pipe = baseline.entrainer(faux_splits())
    (tmp_path / "models").mkdir()
    joblib.dump(pipe, tmp_path / "models" / "baseline.joblib")
    monkeypatch.setattr(predict, "RACINE", tmp_path)

    p = predict.Predicteur("baseline")
    probas, mots = p.expliquer("j'ai peur du noir ce soir")
    assert abs(probas.sum() - 1) < 1e-6
    assert LABELS[probas.argmax()] == "peur"
    mot_principal = max(mots, key=lambda x: x[1])[0]
    assert mot_principal in {"peur", "noir"}
