"""
Expérience A — CNN from scratch pour Cats vs Dogs.

Architecture: 4 blocs convolutionnels (Conv2d + BatchNorm2d + ReLU + MaxPool2d),
puis AdaptiveAvgPool2d, puis tête FC avec Dropout.

Usage:
    python train_scratch.py --epochs 15 --optimizer adam
    python train_scratch.py --epochs 15 --optimizer sgd --lr 0.01 --momentum 0.9
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from utils.metrics import compute_metrics, evaluate_model


# ════════════════════════════════════════════════════════════════════
# 1. Reproductibilité
# ════════════════════════════════════════════════════════════════════
def set_seed(seed: int = 42) -> None:
    """
    Fixe tous les générateurs aléatoires.

    Pourquoi : pour comparer Adam vs SGD ou Exp A vs Exp B, il faut que seule
    la variable testée change. Sinon les écarts dus au hasard polluent la
    comparaison.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN choisit l'algorithme conv le plus rapide → non-déterministe par
    # défaut. On force le mode déterministe pour la reproductibilité, au prix
    # d'un léger ralentissement.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ════════════════════════════════════════════════════════════════════
# 2. Modèle — CNN from scratch
# ════════════════════════════════════════════════════════════════════
class CatDogCNN(nn.Module):
    """
    CNN à 4 blocs convolutionnels pour classification binaire chat/chien.

    Choix d'architecture :

    - Conv2d kernel=3, padding=1, stride=1
        → conserve la taille spatiale (H_out = H_in). On laisse le pooling
          gérer la réduction de résolution.

    - BatchNorm2d après chaque Conv
        → stabilise et accélère l'entraînement, permet learning rates plus
          élevés, effet régularisateur léger.

    - ReLU comme activation
        → simple, dérivée constante 1 pour x>0, évite la disparition du
          gradient des sigmoïdes profondes.

    - MaxPool2d 2×2 stride=2
        → divise H et W par 2, garde l'activation la plus forte de chaque
          fenêtre (= la feature la plus "présente" localement).

    - AdaptiveAvgPool2d(1)
        → remplace une couche FC énorme (256*14*14 → 128 = 6.4M params)
          par un pooling global qui sort 256 features. Modèle plus léger,
          moins sur-apprentissage.

    - Dropout dans la tête FC (pas dans les blocs conv)
        → les FC concentrent l'essentiel des paramètres → c'est là que le
          sur-apprentissage frappe. On l'évite dans les conv pour ne pas
          se battre avec BatchNorm.
    """

    def __init__(self, num_classes: int = 2, dropout_p: float = 0.5):
        super().__init__()

        # Bloc 1 : 3 → 32 canaux
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        # Bloc 2 : 32 → 64 canaux
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        # Bloc 3 : 64 → 128 canaux
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        # Bloc 4 : 128 → 256 canaux
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Global average pooling : sort [B, 256, 1, 1] indépendamment de l'input
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Tête classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_p),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p * 0.6),  # dropout plus léger sur la dernière FC
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """
        Init He pour les Conv et Linear (adaptée à ReLU).

        Pourquoi : init par défaut PyTorch est correcte mais He
        (kaiming_normal_) est l'optimal théorique pour ReLU — variance des
        activations conservée couche après couche.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)   # [B, 32,  112, 112]
        x = self.block2(x)   # [B, 64,  56,  56]
        x = self.block3(x)   # [B, 128, 28,  28]
        x = self.block4(x)   # [B, 256, 14,  14]
        x = self.gap(x)      # [B, 256, 1,   1]
        x = self.classifier(x)  # [B, num_classes]
        return x


# ════════════════════════════════════════════════════════════════════
# 3. Données
# ════════════════════════════════════════════════════════════════════
def build_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    val_split: float = 0.2,
    num_workers: int = 2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Construit train / val / test loaders.

    - train : avec augmentation (flip, rotation, jitter)
    - val   : sans augmentation, prélevé sur le dossier train (80/20)
    - test  : sans augmentation, dossier test séparé

    Astuce : `random_split` sépare les indices mais ne sait pas appliquer
    deux transforms différents. On indexe donc deux ImageFolder identiques
    (mêmes fichiers, mêmes labels) avec des transforms différents, puis
    on prend les bons indices avec le même seed.
    """
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(255),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_train_aug = datasets.ImageFolder(f"{data_dir}/train", transform=train_tf)
    full_train_clean = datasets.ImageFolder(f"{data_dir}/train", transform=eval_tf)
    test_set = datasets.ImageFolder(f"{data_dir}/test", transform=eval_tf)

    n_total = len(full_train_aug)
    n_val = int(val_split * n_total)
    n_train = n_total - n_val

    gen_a = torch.Generator().manual_seed(seed)
    train_subset, _ = random_split(full_train_aug, [n_train, n_val], generator=gen_a)
    gen_b = torch.Generator().manual_seed(seed)
    _, val_subset = random_split(full_train_clean, [n_train, n_val], generator=gen_b)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)

    info = {
        "n_train": len(train_subset),
        "n_val": len(val_subset),
        "n_test": len(test_set),
        "classes": full_train_aug.class_to_idx,
    }
    return train_loader, val_loader, test_loader, info


# ════════════════════════════════════════════════════════════════════
# 4. Boucle d'entraînement
# ════════════════════════════════════════════════════════════════════
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 15,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    save_path: str = "models/cnn_scratch_best.pth",
) -> tuple[nn.Module, dict]:
    """
    Entraîne le modèle, sauvegarde celui qui a la val_loss la plus basse.

    Logs par epoch : train_loss, val_loss, accuracy, précision, recall.
    """
    history = {
        "train_loss": [], "val_loss": [],
        "val_acc": [], "val_precision": [], "val_recall": [],
        "lr": [],
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        t0 = time.time()

        # ─── TRAIN ──────────────────────────────────────────────
        # model.train() active Dropout et fait que BatchNorm utilise les
        # stats du batch courant (et met à jour les moyennes mobiles).
        model.train()
        running_loss = 0.0
        n_samples = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            # Reset des gradients (PyTorch les accumule par défaut).
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()       # calcule ∂L/∂poids via autograd
            optimizer.step()      # met à jour les poids

            running_loss += loss.item() * imgs.size(0)
            n_samples += imgs.size(0)

        train_loss = running_loss / max(n_samples, 1)

        # ─── VALIDATION ─────────────────────────────────────────
        val_stats = evaluate_model(model, val_loader, criterion, device)

        # Scheduler (optionnel) — step à la fin de l'epoch
        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["loss"])
        history["val_acc"].append(val_stats["accuracy"])
        history["val_precision"].append(val_stats["precision"])
        history["val_recall"].append(val_stats["recall"])
        history["lr"].append(current_lr)

        improved = val_stats["loss"] < best_val_loss
        if improved:
            best_val_loss = val_stats["loss"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)

        print(
            f"Epoch {epoch + 1:02d}/{num_epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_stats['loss']:.4f} | "
            f"acc={val_stats['accuracy']:.3f} | "
            f"prec={val_stats['precision']:.3f} | "
            f"rec={val_stats['recall']:.3f} | "
            f"lr={current_lr:.1e} | "
            f"{time.time() - t0:.1f}s "
            f"{'★ best' if improved else ''}"
        )

    model.load_state_dict(best_state)
    return model, history


# ════════════════════════════════════════════════════════════════════
# 5. Main
# ════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CNN from scratch — Cats vs Dogs")
    p.add_argument("--data-dir", type=str, default="Cat_Dog_data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--momentum", type=float, default=0.9, help="SGD seulement")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    p.add_argument("--scheduler", type=str, default="cosine",
                   choices=["none", "step", "cosine"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-path", type=str, default="models/cnn_scratch_best.pth")
    p.add_argument("--history-path", type=str, default="models/history_scratch.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    # Données
    train_loader, val_loader, test_loader, info = build_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"Train: {info['n_train']} | Val: {info['n_val']} | Test: {info['n_test']}")
    print(f"Classes: {info['classes']}")

    # Modèle
    model = CatDogCNN(num_classes=2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paramètres entraînables : {n_params:,}")

    # Loss + optimiseur
    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)

    # Scheduler (bonus)
    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None

    # Entraînement
    print(f"\n=== Entraînement ({args.optimizer.upper()}, {args.epochs} epochs) ===")
    model, history = train_model(
        model, train_loader, val_loader, criterion, optimizer, device,
        num_epochs=args.epochs, scheduler=scheduler, save_path=args.save_path,
    )

    # Sauvegarde de l'historique
    Path(args.history_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Évaluation finale sur le test set
    # On recharge depuis le disque pour valider la persistance.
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
