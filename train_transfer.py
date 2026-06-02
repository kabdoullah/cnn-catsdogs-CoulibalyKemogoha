"""
Expérience B — Transfer Learning pour Cats vs Dogs.

Backbones supportés : ResNet18 et MobileNetV2 (pré-entraînés sur ImageNet).

Modes :
    - feature_extraction : gèle tout le backbone, entraîne uniquement la tête
    - fine_tuning        : tous les poids entraînables, lr réduit sur le backbone
                           via deux groupes de paramètres dans l'optimiseur

Usage:
    python train_transfer.py --epochs 10 --backbone resnet18 --mode fine_tuning
    python train_transfer.py --epochs 5  --backbone mobilenet_v2 --mode feature_extraction
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

# Réutilise tout le pipeline de l'Expérience A
from train_scratch import build_dataloaders, set_seed
from utils.metrics import evaluate_model


# ════════════════════════════════════════════════════════════════════
# 1. Modèle — backbone pré-entraîné + nouvelle tête
# ════════════════════════════════════════════════════════════════════
def build_transfer_model(
    backbone: str = "resnet18",
    num_classes: int = 2,
    mode: str = "fine_tuning",
) -> tuple[nn.Module, list]:
    """
    Construit le modèle de transfer learning.

    Renvoie (modèle, param_groups) où param_groups est une liste de dicts
    prête à être passée à l'optimiseur (lr différent pour backbone vs tête
    en mode fine_tuning).

    Choix d'architecture :

    - ResNet18 : profondeur 18 couches, 11M params, rapide, robuste.
        → la dernière couche `model.fc` est un Linear(512 → 1000) qu'on
          remplace par Linear(512 → 2).

    - MobileNetV2 : 3.5M params, optimisé pour mobile/edge, depthwise conv.
        → `model.classifier` est un Sequential se terminant par Linear(1280 → 1000).
          On remplace `classifier[1]`.

    Pourquoi pré-entraîné sur ImageNet : le backbone a appris des features
    visuelles générales (bords, textures, formes d'animaux) sur 1.2M images.
    On hérite de cette "expertise visuelle" → convergence rapide même avec
    relativement peu de données spécifiques.
    """
    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        # On remplace la dernière couche par notre tête binaire.
        # Note : on garde l'architecture simple ici (1 Linear). On aurait pu
        # ajouter Dropout + FC intermédiaire, mais avec ~22k images le bénéfice
        # est marginal et on risque le sur-apprentissage de la tête.
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.fc
        backbone_params = [p for n, p in model.named_parameters()
                           if not n.startswith("fc.")]

    elif backbone == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.classifier
        backbone_params = [p for n, p in model.named_parameters()
                           if not n.startswith("classifier.")]
    else:
        raise ValueError(f"Backbone inconnu : {backbone}")

    if mode == "feature_extraction":
        # Gèle le backbone : pas de gradient calculé, poids inchangés.
        for p in backbone_params:
            p.requires_grad = False
        # Seuls les params de la tête sont entraînables.
        param_groups = [
            {"params": [p for p in head_module.parameters() if p.requires_grad],
             "lr": 1e-3},
        ]
    elif mode == "fine_tuning":
        # Tout est entraînable, mais on met un lr beaucoup plus petit sur le
        # backbone (les features sont déjà bonnes, on les ajuste finement)
        # et un lr normal sur la nouvelle tête (qui démarre de zéro).
        param_groups = [
            {"params": backbone_params, "lr": 1e-4},
            {"params": [p for p in head_module.parameters() if p.requires_grad],
             "lr": 1e-3},
        ]
    else:
        raise ValueError(f"Mode inconnu : {mode}")

    return model, param_groups


# ════════════════════════════════════════════════════════════════════
# 2. Boucle d'entraînement (identique à l'Exp A, dupliquée pour clarté)
# ════════════════════════════════════════════════════════════════════
def train_transfer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 10,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    save_path: str = "models/transfer_best.pth",
) -> tuple[nn.Module, dict]:
    history = {
        "train_loss": [], "val_loss": [],
        "val_acc": [], "val_precision": [], "val_recall": [],
        "lr_backbone": [], "lr_head": [],
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            n_samples += imgs.size(0)

        train_loss = running_loss / max(n_samples, 1)
        val_stats = evaluate_model(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        # Récupère les lr (potentiellement deux groupes)
        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_head = optimizer.param_groups[-1]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["loss"])
        history["val_acc"].append(val_stats["accuracy"])
        history["val_precision"].append(val_stats["precision"])
        history["val_recall"].append(val_stats["recall"])
        history["lr_backbone"].append(lr_backbone)
        history["lr_head"].append(lr_head)

        improved = val_stats["loss"] < best_val_loss
        if improved:
            best_val_loss = val_stats["loss"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)

        print(
            f"Epoch {epoch + 1:02d}/{num_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_stats['loss']:.4f} | "
            f"acc={val_stats['accuracy']:.3f} | "
            f"prec={val_stats['precision']:.3f} | rec={val_stats['recall']:.3f} | "
            f"lr_bb={lr_backbone:.1e} lr_head={lr_head:.1e} | "
            f"{time.time() - t0:.1f}s "
            f"{'★ best' if improved else ''}"
        )

    model.load_state_dict(best_state)
    return model, history


# ════════════════════════════════════════════════════════════════════
# 3. Main
# ════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transfer Learning — Cats vs Dogs")
    p.add_argument("--data-dir", type=str, default="Cat_Dog_data")
    p.add_argument("--backbone", type=str, default="resnet18",
                   choices=["resnet18", "mobilenet_v2"])
    p.add_argument("--mode", type=str, default="fine_tuning",
                   choices=["fine_tuning", "feature_extraction"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--scheduler", type=str, default="cosine",
                   choices=["none", "step", "cosine"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-path", type=str, default="models/transfer_best.pth")
    p.add_argument("--history-path", type=str, default="models/history_transfer.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    # Données — mêmes loaders que pour l'Exp A → comparaison équitable
    train_loader, val_loader, test_loader, info = build_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"Train: {info['n_train']} | Val: {info['n_val']} | Test: {info['n_test']}")
    print(f"Classes: {info['classes']}")

    # Modèle
    model, param_groups = build_transfer_model(
        backbone=args.backbone,
        num_classes=2,
        mode=args.mode,
    )
    model = model.to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Backbone : {args.backbone}  | Mode : {args.mode}")
    print(f"Params totaux : {n_total:,} | Entraînables : {n_trainable:,} "
          f"({100 * n_trainable / n_total:.1f}%)")

    # Loss + optimiseur (un seul optimiseur, deux groupes de params avec lr différents)
    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(param_groups, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(param_groups, momentum=0.9,
                                    weight_decay=args.weight_decay)

    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None

    # Entraînement
    print(f"\n=== Entraînement ({args.backbone}, {args.mode}, {args.epochs} epochs) ===")
    model, history = train_transfer(
        model, train_loader, val_loader, criterion, optimizer, device,
        num_epochs=args.epochs, scheduler=scheduler, save_path=args.save_path,
    )

    Path(args.history_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Évaluation sur test set — recharge depuis le disque
    print("\n=== Évaluation sur le test set (best model rechargé) ===")
    model.load_state_dict(torch.load(args.save_path, map_location=device))
    test_stats = evaluate_model(model, test_loader, criterion, device)
    print(
        f"Test loss={test_stats['loss']:.4f} | "
        f"acc={test_stats['accuracy']:.4f} | "
        f"prec={test_stats['precision']:.4f} | "
        f"rec={test_stats['recall']:.4f}"
    )
    print(f"TP={test_stats['tp']} FP={test_stats['fp']} "
          f"FN={test_stats['fn']} TN={test_stats['tn']}")


if __name__ == "__main__":
    main()
