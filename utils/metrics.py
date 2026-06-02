"""
Métriques de classification binaire pour le TP Cats vs Dogs.

Implémentation maison (sans sklearn) basée sur TP / FP / FN / TN, plus un
helper `evaluate_model` qui parcourt un DataLoader et renvoie les métriques.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn


def compute_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    positive_class: int = 1,
) -> Dict[str, float]:
    """
    Calcule accuracy / précision / recall à partir des labels et prédictions.

    Convention :
        - Accuracy  = (TP + TN) / total              → % global de bonnes réponses
        - Précision = TP / (TP + FP)                 → quand le modèle dit "positif",
                                                       à quelle fréquence il a raison
        - Recall    = TP / (TP + FN)                 → parmi les vrais positifs,
                                                       combien sont détectés

    Pourquoi pas l'accuracy seule : elle ment quand les classes sont
    déséquilibrées. Précision et recall donnent une vue complémentaire.
    """
    y_true = y_true.view(-1)
    y_pred = y_pred.view(-1)

    tp = ((y_pred == positive_class) & (y_true == positive_class)).sum().item()
    fp = ((y_pred == positive_class) & (y_true != positive_class)).sum().item()
    fn = ((y_pred != positive_class) & (y_true == positive_class)).sum().item()
    tn = ((y_pred != positive_class) & (y_true != positive_class)).sum().item()

    total = max(tp + tn + fp + fn, 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Évalue un modèle sur un DataLoader complet.

    Renvoie {loss, accuracy, precision, recall, tp, fp, fn, tn}.
    Désactive le calcul du graphe d'autograd (@torch.no_grad) pour économiser
    mémoire et accélérer.
    """
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        n_samples += imgs.size(0)

        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    avg_loss = total_loss / max(n_samples, 1)
    metrics = compute_metrics(torch.cat(all_labels), torch.cat(all_preds))
    metrics["loss"] = avg_loss
    return metrics
