# CNN Cats vs Dogs — TP Deep Learning

**Auteur** : Coulibaly Abdoullah
**Cours** : Deep Learning — Master 1 IA, DIT (Dakar Institute of Technology)
**Date** : Mai 2026

## Objectif

Classification binaire chat / chien en comparant deux approches :

1. **Expérience A** — CNN entraîné from scratch (3 blocs convolutionnels avec BatchNorm + Dropout).
2. **Expérience B** — Transfer learning avec ResNet18 pré-entraîné sur ImageNet.

Comparaison des optimiseurs (SGD vs Adam), des courbes de convergence, et des
métriques finales (accuracy, précision, recall, matrice de confusion).

## Dataset

- **Source** : Udacity Cats vs Dogs
- **Structure attendue** :
  ```
  Cat_Dog_data/
  ├── train/
  │   ├── cat/   (~11 250 images)
  │   └── dog/   (~11 250 images)
  └── test/
      ├── cat/   (~1 250 images)
      └── dog/   (~1 250 images)
  ```
- **Non inclus dans le repo** (volume trop important). À télécharger puis placer dans `Cat_Dog_data/` à la racine.

## Environnement

- Python 3.10+
- PyTorch 2.x + torchvision
- GPU utilisé : Tesla T4 (Google Colab)

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### Expérience A — CNN from scratch
```bash
python train_scratch.py --epochs 15 --batch-size 64 --optimizer adam
python train_scratch.py --epochs 15 --batch-size 64 --optimizer sgd
```

### Expérience B — Transfer Learning
```bash
python train_transfer.py --epochs 10 --backbone resnet18
```

### Notebook
Ouvrir `notebook_solutions.ipynb` (toutes les cellules TODO complétées + visualisations comparatives).

## Résultats

Évaluation sur le test set (2500 images, seed=42, Colab T4) :

| Modèle              | Optimiseur | Test Loss | Test Accuracy | Précision | Recall  | F1     |
|---------------------|------------|----------:|--------------:|----------:|--------:|-------:|
| CNN from scratch    | Adam       | 0.4097    | **0.8160**    | 0.8086    | 0.8280  | 0.8182 |
| CNN from scratch    | SGD        | *à venir* | *à venir*     | *à venir* | *à venir* | *à venir* |
| ResNet18 (transfer) | Adam       | 0.0223    | **0.9908**    | 0.9920    | 0.9896  | 0.9908 |

**Matrice de confusion** (classe positive = chien) :

| Modèle              | TP    | FP  | FN  | TN    |
|---------------------|------:|----:|----:|------:|
| CNN scratch (Adam)  | 1035  | 245 | 215 | 1005  |
| ResNet18 (transfer) | 1237  |  10 |  13 | 1240  |

**Observations** :
- Transfer learning gagne de **+17.5 pts** d'accuracy sur le CNN from scratch — confirme que les features ImageNet (chats, chiens et autres animaux déjà présents dans les 1000 classes) sont quasi-parfaites pour cette tâche.
- ResNet18 fait seulement **23 erreurs sur 2500** (10 FP + 13 FN) → presque équilibré entre les deux types d'erreurs.
- Le CNN from scratch a un léger biais vers la classe « chien » (245 FP vs 215 FN) — surdétecte un peu les chiens.

## Structure du projet

```
cnn-catsdogs-Coulibaly/
├── README.md
├── requirements.txt
├── .gitignore
├── notebook_solutions.ipynb   # cellules TODO complétées + visualisations
├── train_scratch.py           # Expérience A — CNN from scratch
├── train_transfer.py          # Expérience B — Transfer learning
├── models/                    # checkpoints .pth (ignorés par git)
├── data/                      # données (ignorées par git)
└── utils/
    └── metrics.py             # accuracy, précision, recall
```

## Reproductibilité

Tous les générateurs aléatoires sont fixés à `seed=42` (Python `random`, NumPy,
PyTorch CPU et CUDA). cuDNN est forcé en mode déterministe. Voir
`set_seed()` dans `train_scratch.py`.
