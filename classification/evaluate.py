import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import classification.config as C


def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, data, fmt, subtitle in zip(
        axes,
        [cm, cm_norm],
        ["d", ".2%"],
        ["Comptes bruts", "Normalisee (recall)"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=C.CLASSES, yticklabels=C.CLASSES,
            ax=ax, linewidths=0.5,
        )
        ax.set_xlabel("Predit", fontsize=12)
        ax.set_ylabel("Reel", fontsize=12)
        ax.set_title(f"{title}\n({subtitle})", fontsize=13, fontweight="bold")
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    path = C.OUTPUT_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Matrice de confusion sauvegardee : {path}", flush=True)


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, title, filename):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax1.plot(epochs, train_losses, "b-o", markersize=4, label="Train")
    ax1.plot(epochs, val_losses,   "r-o", markersize=4, label="Val")
    best_ep = int(np.argmin(val_losses)) + 1
    ax1.axvline(best_ep, color="red", linestyle="--", alpha=0.5, label=f"Meilleur (ep. {best_ep})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss (Cross-Entropy)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in train_accs], "b-o", markersize=4, label="Train")
    ax2.plot(epochs, [a * 100 for a in val_accs],   "r-o", markersize=4, label="Val")
    best_acc_ep = int(np.argmax(val_accs)) + 1
    ax2.axvline(best_acc_ep, color="red", linestyle="--", alpha=0.5, label=f"Meilleur (ep. {best_acc_ep})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = C.OUTPUT_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Courbes sauvegardees : {path}", flush=True)


def print_summary_table(results):
    # results = {"Nom modele": {"train_acc": float, "val_acc": float, "test_acc": float}}
    if not results:
        return

    col = max(len(n) for n in results) + 2
    col = max(col, 22)
    w   = 10

    sep = f"+-{'-' * col}-+-{'-' * w}-+-{'-' * w}-+-{'-' * w}-+"
    hdr = f"| {'Modele':<{col}} | {'Train Acc':^{w}} | {'Val Acc':^{w}} | {'Test Acc':^{w}} |"

    print("\n" + "=" * (col + w * 3 + 13))
    print("  TABLEAU RECAPITULATIF")
    print("=" * (col + w * 3 + 13))
    print(sep)
    print(hdr)
    print(sep)
    for name, m in results.items():
        print(
            f"| {name:<{col}} | "
            f"{m.get('train_acc', 0) * 100:>{w - 2}.2f} %  | "
            f"{m.get('val_acc',   0) * 100:>{w - 2}.2f} %  | "
            f"{m.get('test_acc',  0) * 100:>{w - 2}.2f} %  |"
        )
    print(sep)
    print()
