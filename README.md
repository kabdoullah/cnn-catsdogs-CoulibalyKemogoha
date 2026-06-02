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
- GPU utilisé : *à compléter après run* (ex. Tesla T4 sur Google Colab, ou RTX 3060 local)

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

| Modèle              | Optimiseur | Test Accuracy | Précision | Recall |
|---------------------|------------|--------------:|----------:|-------:|
| CNN from scratch    | Adam       | *à remplir*   | *à remplir* | *à remplir* |
| CNN from scratch    | SGD        | *à remplir*   | *à remplir* | *à remplir* |
| ResNet18 (transfer) | Adam       | *à remplir*   | *à remplir* | *à remplir* |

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
