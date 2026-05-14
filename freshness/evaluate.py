import os
import sys
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import freshness.config as C


def compute_metrics(y_true, y_pred, y_score=None):
    m = {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
    }
    roc = None
    if y_score is not None:
        score = y_score if y_score.ndim == 1 else y_score[:, 1]
        fpr, tpr, _ = roc_curve(y_true, score)
        m["AUC"] = auc(fpr, tpr)
        roc = (fpr, tpr, m["AUC"])
    return m, roc


def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=C.CLASSES, yticklabels=C.CLASSES, ax=ax)
    ax.set_xlabel("Predit")
    ax.set_ylabel("Reel")
    ax.set_title(f"Matrice de confusion -- {model_name}")
    plt.tight_layout()
    fname = model_name.replace(" ", "_").replace("/", "-")
    plt.savefig(os.path.join(C.OUTPUT_DIR, f"cm_{fname}.png"), dpi=150)
    plt.close()


def plot_training_curves(history, model_name):
    if history is None:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"],   label="Val")
    ax1.set_title(f"{model_name} -- Loss")
    ax1.set_xlabel("Epoque")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"],   label="Val")
    ax2.set_title(f"{model_name} -- Accuracy")
    ax2.set_xlabel("Epoque")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = model_name.replace(" ", "_").replace("/", "-")
    plt.savefig(os.path.join(C.OUTPUT_DIR, f"curves_{fname}.png"), dpi=150)
    plt.close()


def plot_roc_curves(roc_data):
    # roc_data = {nom_modele: (fpr, tpr, auc_score)}
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, auc_score) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name}  (AUC={auc_score:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Aleatoire")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title("Courbes ROC -- Comparaison des modeles")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(C.OUTPUT_DIR, "roc_curves.png"), dpi=150)
    plt.close()


def print_comparison_table(all_results):
    rows = []
    for name, data in all_results.items():
        m = data["metrics"]
        rows.append({
            "Modele":    name,
            "Accuracy":  f"{m['Accuracy']:.4f}",
            "Precision": f"{m['Precision']:.4f}",
            "Recall":    f"{m['Recall']:.4f}",
            "F1-score":  f"{m['F1']:.4f}",
            "AUC":       f"{m['AUC']:.4f}" if "AUC" in m else "--",
        })

    df = pd.DataFrame(rows)
    sep = "=" * 80
    print(f"\n{sep}")
    print("TABLEAU COMPARATIF -- Classification Fraiche / Abimee (Banane)")
    print(sep)
    print(df.to_string(index=False))
    print(sep)

    df.to_csv(os.path.join(C.OUTPUT_DIR, "comparison_table.csv"), index=False)
    print(f"  Sauvegarde : {os.path.join(C.OUTPUT_DIR, 'comparison_table.csv')}")
    return df
