# Pipeline principale : classification banane fraiche / abimee
# Deux approches :
#   Etape 1 - Random Forest avec features artisanales (HSV + HOG + LBP)
#   Etape 2 - VAE comme detecteur d'anomalies (Deep Learning)
#
# Usage : python freshness/pipeline.py

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import freshness.config as C
from freshness.features  import build_feature_matrix
from freshness.dataset   import get_vae_dataloaders
from freshness.vae       import train_vae, evaluate_vae
from freshness.evaluate  import plot_confusion_matrix, plot_roc_curves

from sklearn.model_selection import train_test_split
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, classification_report,
)


SEP = "=" * 60


def etape1_random_forest():
    print("\n" + SEP)
    print("  ETAPE 1 -- Random Forest (ML Classique)")
    print(SEP)
    print("  Features : histogramme HSV + HOG + LBP (1 786 dimensions)")

    X, y = build_feature_matrix()

    # Meme split que pour le VAE pour que la comparaison soit juste
    test_size = C.VAL_RATIO + C.TEST_RATIO
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=C.SEED
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=C.TEST_RATIO / test_size,
        stratify=y_tmp, random_state=C.SEED
    )

    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(n_estimators=200,
                                          random_state=C.SEED,
                                          n_jobs=-1)),
    ])
    rf.fit(X_tr, y_tr)

    y_pred  = rf.predict(X_te)
    y_proba = rf.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, y_proba)

    metrics = {
        "Accuracy":  accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred, zero_division=0),
        "Recall":    recall_score(y_te, y_pred, zero_division=0),
        "F1":        f1_score(y_te, y_pred, zero_division=0),
        "AUC":       roc_auc_score(y_te, y_proba),
    }

    print(f"\n  Resultats sur {len(y_te)} images de test :")
    for k, v in metrics.items():
        print(f"    {k:<12}: {v:.4f}")
    print()
    print(classification_report(y_te, y_pred, target_names=C.CLASSES))

    plot_confusion_matrix(y_te, y_pred, "Random Forest")
    return metrics, (fpr, tpr, metrics["AUC"]), y_te, y_pred


def etape2_vae():
    print("\n" + SEP)
    print("  ETAPE 2 -- VAE : Detection d'Anomalies (Deep Learning)")
    print(SEP)
    print("  Principe : entraine sur des bananes FRAICHES uniquement.")
    print("  Une banane abimee = anomalie -> erreur de reconstruction elevee.")

    fresh_loader, test_loader = get_vae_dataloaders()
    vae = train_vae(fresh_loader)
    result = evaluate_vae(vae, test_loader)

    m = result["metrics"]
    print(f"\n  Resultats VAE (seuil optimal par critere de Youden) :")
    for k, v in m.items():
        print(f"    {k:<12}: {v:.4f}")

    y_true = []
    for _, lbls in test_loader:
        y_true.extend(lbls.numpy().tolist())
    y_true = np.array(y_true)

    plot_confusion_matrix(y_true, result["y_pred"], "VAE_AnomalyDetection")
    return m, result["roc"]


def afficher_resume(rf_metrics, vae_metrics, rf_roc, vae_roc):
    print("\n" + SEP)
    print("  RESUME -- Comparaison des deux approches")
    print(SEP)
    print(f"\n  {'Metrique':<20s} {'Random Forest':>14s} {'VAE (Anomalie)':>16s}")
    print("  " + "-" * 52)
    for k in ["Accuracy", "Precision", "Recall", "F1", "AUC"]:
        rf_v  = rf_metrics.get(k, 0)
        vae_v = vae_metrics.get(k, 0)
        print(f"  {k:<20s} {rf_v:>14.4f} {vae_v:>16.4f}")

    plot_roc_curves({
        "Random Forest":  rf_roc,
        "VAE (Anomalie)": vae_roc,
    })

    _figure_soutenance(rf_metrics, vae_metrics)
    print(f"\n  Tous les graphiques dans : {C.OUTPUT_DIR}")


def _figure_soutenance(rf_metrics, vae_metrics):
    # Figure pour la soutenance : schema de la pipeline + tableau comparatif
    fig = plt.figure(figsize=(14, 5))
    fig.patch.set_facecolor("#f8f9fa")

    ax = fig.add_axes([0.02, 0.05, 0.38, 0.90])
    ax.axis("off")
    ax.set_title("Pipeline", fontsize=13, fontweight="bold", pad=8)

    blocs = [
        ("Image brute (224x224 px)",         "#4a90d9"),
        ("Pretraitement + Augmentation",      "#5ba85b"),
        ("Features : HSV + HOG + LBP",        "#e8a838"),
        ("Random Forest  (ML Classique)",     "#c0392b"),
        ("--- OU ---",                         None),
        ("VAE  (Deep Learning)",              "#8e44ad"),
        ("Fraiche / Abimee",                  "#2c3e50"),
    ]

    y = 0.93
    for label, color in blocs:
        if color is None:
            ax.text(0.5, y, label, ha="center", va="center",
                    fontsize=10, color="#888888", style="italic")
            y -= 0.10
            continue
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.05, y - 0.065), 0.90, 0.10,
            boxstyle="round,pad=0.01", facecolor=color,
            edgecolor="white", linewidth=1.5
        ))
        ax.text(0.5, y - 0.010, label, ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
        if y > 0.15:
            ax.annotate("", xy=(0.5, y - 0.090), xytext=(0.5, y - 0.067),
                        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.5))
        y -= 0.17

    ax2 = fig.add_axes([0.44, 0.10, 0.54, 0.80])
    ax2.axis("off")
    ax2.set_title("Resultats sur les images de test", fontsize=13,
                  fontweight="bold", pad=10)

    rows = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    c1   = [f"{rf_metrics.get(k, 0):.4f}"  for k in rows]
    c2   = [f"{vae_metrics.get(k, 0):.4f}" for k in rows]

    tbl = ax2.table(
        cellText=list(zip(c1, c2)),
        rowLabels=rows,
        colLabels=["Random Forest", "VAE (Anomalie)"],
        cellLoc="center", loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == -1:
            cell.set_facecolor("#ecf0f1")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor("#ffffff" if r % 2 == 0 else "#f5f6fa")

    out = os.path.join(C.OUTPUT_DIR, "soutenance_pipeline.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Figure soutenance : {out}")


if __name__ == "__main__":
    print(f"\n  Device : {C.DEVICE}  |  Output : {C.OUTPUT_DIR}")
    rf_metrics, rf_roc, _, _ = etape1_random_forest()
    vae_metrics, vae_roc     = etape2_vae()
    afficher_resume(rf_metrics, vae_metrics, rf_roc, vae_roc)
