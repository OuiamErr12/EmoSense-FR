from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from src.data import LABELS, LABELS_AFFICHES


def sauver_matrice_confusion(y_true, y_pred, chemin: Path, titre: str):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        display_labels=[LABELS_AFFICHES[l] for l in LABELS],
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(titre)
    ax.set_xlabel("Émotion prédite")
    ax.set_ylabel("Émotion réelle")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
