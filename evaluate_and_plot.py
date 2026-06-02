"""
Visualisations + matrice de confusion + analyse des erreurs.

Charge les historiques JSON sauvegardés par train_scratch.py et
train_transfer.py, produit :

    1. Courbes train_loss / val_loss / accuracy / précision / recall par epoch
    2. Comparaison côte-à-côte CNN from scratch vs Transfer Learning
    3. Comparaison Adam vs SGD (si les 2 historiques existent)
    4. Matrice de confusion sur le test set (chaque modèle)
    5. Galerie d'images mal classées avec score de confiance

Usage:
    python evaluate_and_plot.py \\
        --history-scratch-adam models/history_scratch.json \\
        --history-scratch-sgd  models/history_scratch_sgd.json \\
        --history-transfer     models/history_transfer.json \\
        --ckpt-scratch         models/cnn_scratch_best.pth \\
        --ckpt-transfer        models/transfer_best.pth \\
        --data-dir Cat_Dog_data \\
        --output-dir reports/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torchvision import datasets, transforms

from train_scratch import CatDogCNN, build_dataloaders
from train_transfer import build_transfer_model


# ════════════════════════════════════════════════════════════════════
# 1. Courbes d'entraînement
# ════════════════════════════════════════════════════════════════════
def plot_training_curves(history: dict, title: str, out_path: Path) -> None:
    """4 sous-plots : loss, accuracy, précision, recall."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    axes[0, 0].plot(epochs, history["train_loss"], label="train", marker="o")
    axes[0, 0].plot(epochs, history["val_loss"], label="val", marker="s")
    axes[0, 0].set(title="Loss", xlabel="epoch", ylabel="loss"); axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs, history["val_acc"], color="green", marker="o")
    axes[0, 1].set(title="Accuracy (val)", xlabel="epoch", ylabel="accuracy"); axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(epochs, history["val_precision"], color="orange", marker="o")
    axes[1, 0].set(title="Précision (val)", xlabel="epoch", ylabel="precision"); axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(epochs, history["val_recall"], color="red", marker="o")
    axes[1, 1].set(title="Recall (val)", xlabel="epoch", ylabel="recall"); axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ════════════════════════════════════════════════════════════════════
# 2. Comparaison côte-à-côte de plusieurs runs
# ════════════════════════════════════════════════════════════════════
def plot_comparison(histories: dict[str, dict], out_path: Path,
                    title: str = "Comparaison") -> None:
    """
    histories = {"label1": history_dict, "label2": history_dict, ...}
    Trace 4 sous-plots (loss, acc, prec, rec), une courbe par label.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    metrics = [
        ("val_loss", "Validation Loss", axes[0, 0]),
        ("val_acc", "Accuracy", axes[0, 1]),
        ("val_precision", "Précision", axes[1, 0]),
        ("val_recall", "Recall", axes[1, 1]),
    ]

    for key, name, ax in metrics:
        for label, h in histories.items():
            epochs = range(1, len(h[key]) + 1)
            ax.plot(epochs, h[key], marker="o", label=label)
        ax.set(title=name, xlabel="epoch", ylabel=name.lower())
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ════════════════════════════════════════════════════════════════════
# 3. Matrice de confusion
# ════════════════════════════════════════════════════════════════════
@torch.no_grad()
def collect_predictions(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Renvoie (y_true, y_pred, probas) sur tout le loader."""
    model.eval()
    y_true_all, y_pred_all, proba_all = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probas = torch.softmax(logits, dim=1)
        preds = probas.argmax(dim=1)
        y_true_all.append(labels.numpy())
        y_pred_all.append(preds.cpu().numpy())
        proba_all.append(probas.cpu().numpy())
    return (np.concatenate(y_true_all),
            np.concatenate(y_pred_all),
            np.concatenate(proba_all))


def plot_confusion_matrix(y_true, y_pred, classes, title, out_path: Path) -> None:
    """Matrice de confusion avec annotations et heatmap seaborn."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "count"})
    plt.title(title, fontweight="bold")
    plt.xlabel("Prédiction")
    plt.ylabel("Vérité")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")
    # Texte récap
    tn, fp, fn, tp = cm.ravel()
    print(f"  TN={tn} FP={fp} FN={fn} TP={tp}")


# ════════════════════════════════════════════════════════════════════
# 4. Images mal classifiées
# ════════════════════════════════════════════════════════════════════
def show_misclassified(model: nn.Module, data_dir: str, classes: list[str],
                       device, out_path: Path, n_show: int = 8) -> None:
    """
    Trouve les images mal classées avec la plus haute confiance (= les pires
    erreurs, celles où le modèle s'est trompé en étant très sûr de lui)
    et les affiche dans une grille.
    """
    eval_tf = transforms.Compose([
        transforms.Resize(255),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_set = datasets.ImageFolder(f"{data_dir}/test", transform=eval_tf)
    loader = torch.utils.data.DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2)

    model.eval()
    bad = []  # (confidence, true, pred, idx)
    idx = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            probas = torch.softmax(model(imgs), dim=1)
            preds = probas.argmax(dim=1)
            confs = probas.max(dim=1).values
            for i in range(len(labels)):
                if preds[i].item() != labels[i].item():
                    bad.append((confs[i].item(), labels[i].item(),
                                preds[i].item(), idx + i))
            idx += len(labels)

    # Trie par confiance décroissante = erreurs les plus "embarrassantes"
    bad.sort(reverse=True)
    bad = bad[:n_show]

    # Pour réafficher les images, on les recharge sans normalize
    plain_tf = transforms.Compose([
        transforms.Resize(255),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    plain_set = datasets.ImageFolder(f"{data_dir}/test", transform=plain_tf)

    n_cols = 4
    n_rows = (len(bad) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for ax, (conf, true_lbl, pred_lbl, k) in zip(axes, bad):
        img, _ = plain_set[k]
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(
            f"Vrai: {classes[true_lbl]}\nPrédit: {classes[pred_lbl]} ({conf:.1%})",
            color="red", fontsize=10,
        )
        ax.axis("off")
    for ax in axes[len(bad):]:
        ax.axis("off")

    plt.suptitle("Images mal classifiées (par confiance décroissante)",
                 fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")
    print(f"  {len(bad)} erreurs analysées. Causes probables à commenter :")
    print(f"    - éclairage extrême / contre-jour")
    print(f"    - animal partiellement caché ou de dos")
    print(f"    - races atypiques (chats qui ressemblent à des chiens et inversement)")
    print(f"    - présence d'autres objets dominants dans l'image")


# ════════════════════════════════════════════════════════════════════
# 5. Main
# ════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--history-scratch-adam", type=str, default="models/history_scratch.json")
    p.add_argument("--history-scratch-sgd", type=str, default=None)
    p.add_argument("--history-transfer", type=str, default="models/history_transfer.json")
    p.add_argument("--ckpt-scratch", type=str, default="models/cnn_scratch_best.pth")
    p.add_argument("--ckpt-transfer", type=str, default="models/transfer_best.pth")
    p.add_argument("--transfer-backbone", type=str, default="resnet18")
    p.add_argument("--data-dir", type=str, default="Cat_Dog_data")
    p.add_argument("--output-dir", type=str, default="reports")
    return p.parse_args()


def load_json(path: str) -> dict | None:
    if path is None or not Path(path).exists():
        print(f"⚠ Skip (fichier absent) : {path}")
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ─── 1. Courbes par modèle ──────────────────────────────────
    hist_scratch = load_json(args.history_scratch_adam)
    hist_sgd = load_json(args.history_scratch_sgd)
    hist_transfer = load_json(args.history_transfer)

    if hist_scratch is not None:
        plot_training_curves(hist_scratch, "Exp A — CNN from scratch (Adam)",
                             out_dir / "curves_scratch_adam.png")
    if hist_sgd is not None:
        plot_training_curves(hist_sgd, "Exp A — CNN from scratch (SGD)",
                             out_dir / "curves_scratch_sgd.png")
    if hist_transfer is not None:
        plot_training_curves(hist_transfer, "Exp B — Transfer Learning",
                             out_dir / "curves_transfer.png")

    # ─── 2. Comparaison Adam vs SGD ─────────────────────────────
    if hist_scratch is not None and hist_sgd is not None:
        plot_comparison(
            {"Adam": hist_scratch, "SGD": hist_sgd},
            out_dir / "compare_adam_vs_sgd.png",
            title="CNN from scratch — Adam vs SGD",
        )

    # ─── 3. Comparaison Exp A vs Exp B ──────────────────────────
    if hist_scratch is not None and hist_transfer is not None:
        plot_comparison(
            {"CNN from scratch": hist_scratch, "Transfer Learning": hist_transfer},
            out_dir / "compare_scratch_vs_transfer.png",
            title="Exp A vs Exp B (validation)",
        )

    # ─── 4. Matrices de confusion + images mal classées ─────────
    # On reconstruit les loaders pour avoir le test set
    _, _, test_loader, info = build_dataloaders(args.data_dir, batch_size=64,
                                                num_workers=2, seed=42)
    class_names = [k for k, _ in sorted(info["classes"].items(), key=lambda kv: kv[1])]

    if Path(args.ckpt_scratch).exists():
        print("\n→ Évaluation modèle from scratch")
        model = CatDogCNN(num_classes=2).to(device)
        model.load_state_dict(torch.load(args.ckpt_scratch, map_location=device))
        y_true, y_pred, _ = collect_predictions(model, test_loader, device)
        plot_confusion_matrix(y_true, y_pred, class_names,
                              "Matrice de confusion — CNN from scratch",
                              out_dir / "cm_scratch.png")
        show_misclassified(model, args.data_dir, class_names, device,
                           out_dir / "misclassified_scratch.png")

    if Path(args.ckpt_transfer).exists():
        print("\n→ Évaluation modèle transfer learning")
        model, _ = build_transfer_model(backbone=args.transfer_backbone, num_classes=2)
        model = model.to(device)
        model.load_state_dict(torch.load(args.ckpt_transfer, map_location=device))
        y_true, y_pred, _ = collect_predictions(model, test_loader, device)
        plot_confusion_matrix(y_true, y_pred, class_names,
                              "Matrice de confusion — Transfer Learning",
                              out_dir / "cm_transfer.png")
        show_misclassified(model, args.data_dir, class_names, device,
                           out_dir / "misclassified_transfer.png")

    print(f"\n✓ Visualisations dans {out_dir}/")


if __name__ == "__main__":
    main()
