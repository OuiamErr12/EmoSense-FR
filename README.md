# EmoSense-FR

Reconnaissance de l'émotion dominante dans un texte en français, avec une explication des mots qui ont le plus pesé dans la décision.

Je suis élève-ingénieure en IA et Data Science et je suis aussi un Master de psychologie clinique. Ce projet me sert à comparer une approche classique de NLP et un modèle Transformer sur une tâche proche de la psychologie : reconnaître une émotion dans un texte écrit.

> Ce projet est un exercice d'apprentissage. Le modèle ne pose aucun diagnostic et ne doit pas être utilisé pour évaluer l'état psychologique d'une personne.

## Ce que fait le projet

- Entraîne un modèle de référence : **TF-IDF + régression logistique**.
- Fine-tune **CamemBERT** (`camembert-base`) sur la même tâche.
- Compare les deux modèles sur le jeu de test (F1 macro, rapport par classe, matrice de confusion).
- Explique chaque prédiction par **occlusion** : on retire les mots un par un et on mesure la baisse de probabilité de l'émotion prédite.
- Propose une démo **Streamlit** pour tester ses propres phrases.

## Données

[French-emotion](https://huggingface.co/datasets/JusteLeo/French-emotion) (licence MIT) : 14 000 phrases en français, 7 émotions équilibrées (colère, dégoût, joie, neutre, peur, surprise, tristesse).

| Split | Phrases |
|---|---|
| train | 9 800 |
| validation | 2 100 |
| test | 2 100 |

Les phrases ont été **générées par un LLM** puis filtrées, et les cas ambigus ou mélangés ont été retirés. Les scores obtenus ici seront donc plus élevés que sur de vrais textes, qui mélangent souvent plusieurs émotions.

## Résultats

| Modèle | F1 macro (test) |
|---|---|
| TF-IDF + régression logistique | _à compléter_ |
| CamemBERT fine-tuné | _à compléter_ |

Matrices de confusion : `reports/baseline_confusion.png` et `reports/camembert_confusion.png`.

## Lancer le projet

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m src.baseline           # modèle de référence (quelques secondes)
python -m src.train_camembert    # CamemBERT (GPU conseillé)
streamlit run app.py             # démo
python -m pytest                 # tests
```

Sans GPU, le plus simple est d'ouvrir `entrainement_colab.ipynb` dans Google Colab avec un GPU T4 (environ 10 minutes). Pour un essai rapide sur CPU : `python -m src.train_camembert --max-train 1000 --epochs 1`.

## Structure

```
app.py                     démo Streamlit
entrainement_colab.ipynb   entraînement et comparaison sur Colab
src/data.py                chargement du jeu de données
src/baseline.py            TF-IDF + régression logistique
src/train_camembert.py     fine-tuning de CamemBERT
src/predict.py             prédiction et explication par occlusion
src/metrics.py             matrices de confusion
tests/                     tests sans téléchargement
```

## Limites

- Données synthétiques : il faudrait tester le modèle sur des textes réels annotés par des humains.
- Une seule émotion par phrase, alors qu'un texte réel en contient souvent plusieurs.
- L'explication par occlusion est simple : elle ne tient pas compte des interactions entre les mots (par exemple « pas content »).
- Le français uniquement ; une suite possible serait la darija.
