"""Fine-tuning de CamemBERT pour la classification des émotions.

Usage : python -m src.train_camembert [--epochs 3] [--batch 16] [--max-train N]
Sortie : models/camembert/ et reports/camembert_report.txt

Sur CPU, l'entraînement complet prend plusieurs heures : utilisez Google Colab
avec un GPU (Exécution > Modifier le type d'exécution > T4), environ 10 minutes.
Pour un essai rapide sur CPU : --max-train 1000 --epochs 1.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score

from src.data import LABELS, charger_donnees
from src.metrics import sauver_matrice_confusion

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELE = RACINE / "models" / "camembert"
MODELE_BASE = "camembert-base"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--max-train", type=int, default=None, help="limiter le nombre d'exemples (essai rapide)")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    splits = charger_donnees()
    if args.max_train:
        splits["train"] = splits["train"].sample(n=min(args.max_train, len(splits["train"])), random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(MODELE_BASE)

    def tokeniser(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_len)

    ds = {s: Dataset.from_pandas(df, preserve_index=False).map(tokeniser, batched=True) for s, df in splits.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODELE_BASE,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
    )

    def calculer_metriques(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1_macro": f1_score(labels, preds, average="macro"), "accuracy": (preds == labels).mean()}

    training_args = TrainingArguments(
        output_dir=str(RACINE / "models" / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        save_total_limit=1,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        seed=42,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=calculer_metriques,
    )
    trainer.train()

    sortie = trainer.predict(ds["test"])
    preds = np.argmax(sortie.predictions, axis=-1)
    y = splits["test"]["label"].to_numpy()
    f1 = f1_score(y, preds, average="macro")
    rapport = classification_report(y, preds, labels=list(range(len(LABELS))), target_names=LABELS, digits=3)
    texte = f"== Test : F1 macro = {f1:.3f}\n{rapport}\n"

    DOSSIER_MODELE.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(DOSSIER_MODELE))
    tokenizer.save_pretrained(str(DOSSIER_MODELE))
    (RACINE / "reports").mkdir(exist_ok=True)
    (RACINE / "reports" / "camembert_report.txt").write_text(texte, encoding="utf-8")
    sauver_matrice_confusion(y, preds, RACINE / "reports" / "camembert_confusion.png", titre="CamemBERT (test)")
    print(texte)
    print(f"Modèle enregistré dans {DOSSIER_MODELE}")


if __name__ == "__main__":
    main()
