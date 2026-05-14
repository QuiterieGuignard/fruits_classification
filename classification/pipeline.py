# Pipeline principale -- Classification de fruits (banane, fraise, tomate)
# 3 modeles compares :
#   Etape 1 - Random Forest    (baseline ML classique, deja entraine)
#   Etape 2 - CNN Simple       (deep learning from scratch)
#   Etape 3 - ResNet18         (transfer learning / fine-tuning)
#
# Usage : python classification/pipeline.py

import sys
import os
import time
import copy
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn as nn
import torchvision.models as models
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import classification.config as C
from classification.dataset  import get_rf_arrays, get_dataloaders
from classification.models   import SimpleCNN
from classification.evaluate import plot_confusion_matrix, plot_training_curves, print_summary_table

from sklearn.metrics import accuracy_score

SEP = "=" * 60


# ==============================================================================
#  ETAPE 1 -- Random Forest (deja entraine, on charge et on evalue)
# ==============================================================================
def etape1_random_forest():
    print("\n" + SEP)
    print("  ETAPE 1 -- Random Forest (ML Classique)")
    print(SEP)

    if not C.RF_MODEL.exists():
        print(f"  Modele introuvable : {C.RF_MODEL}")
        print("  Lance d'abord le script d'entrainement RF.")
        return None

    print(f"  Chargement du modele : {C.RF_MODEL.name}", flush=True)
    model = joblib.load(C.RF_MODEL)

    X_train, X_val, X_test, y_train, y_val, y_test, le = get_rf_arrays()

    y_pred_train = model.predict(X_train)
    y_pred_val   = model.predict(X_val)
    y_pred_test  = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    val_acc   = accuracy_score(y_val,   y_pred_val)
    test_acc  = accuracy_score(y_test,  y_pred_test)

    print(f"\n  Train Accuracy : {train_acc * 100:.2f}%", flush=True)
    print(f"  Val   Accuracy : {val_acc   * 100:.2f}%", flush=True)
    print(f"  Test  Accuracy : {test_acc  * 100:.2f}%", flush=True)

    plot_confusion_matrix(y_test, y_pred_test,
                          title    = "Random Forest -- Matrice de Confusion",
                          filename = "rf_confusion_matrix.png")

    return {"train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc}


# ==============================================================================
#  ETAPE 2 -- CNN Simple (from scratch)
# ==============================================================================
def _train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    t0 = time.time()

    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(C.DEVICE), labels.to(C.DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

        if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(loader):
            done    = batch_idx + 1
            elapsed = time.time() - t0
            eta     = elapsed / done * (len(loader) - done)
            pct     = done / len(loader)
            bar     = "#" * int(pct * 20) + "." * (20 - int(pct * 20))
            print(
                f"    [{bar}] {done:3d}/{len(loader)} "
                f"loss={loss.item():.4f}  acc={correct / total * 100:.1f}%  ETA {eta:.0f}s",
                flush=True,
            )
    return total_loss / total, correct / total


@torch.no_grad()
def _evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(C.DEVICE), labels.to(C.DEVICE)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def _training_loop(model, train_loader, val_loader, criterion, optimizer,
                   num_epochs, patience, label=""):
    best_val_acc, best_weights, patience_count = 0.0, None, 0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    print(f"\n  {label} -- {num_epochs} epochs max (patience={patience})...\n", flush=True)
    t_start = time.time()

    for epoch in range(1, num_epochs + 1):
        print(f"  -- Epoch {epoch}/{num_epochs} --", flush=True)
        t_ep = time.time()

        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss,   val_acc, _, _ = _evaluate(model, val_loader, criterion)

        train_losses.append(train_loss); val_losses.append(val_loss)
        train_accs.append(train_acc);   val_accs.append(val_acc)

        print(f"    Train loss={train_loss:.4f}  acc={train_acc * 100:.2f}%", flush=True)
        print(f"    Val   loss={val_loss:.4f}  acc={val_acc * 100:.2f}%", flush=True)
        print(f"    Epoch en {time.time() - t_ep:.1f}s", flush=True)

        if val_acc > best_val_acc:
            best_val_acc  = val_acc
            best_weights  = copy.deepcopy(model.state_dict())
            patience_count = 0
            print(f"    Meilleur modele ! val_acc={best_val_acc * 100:.2f}%", flush=True)
        else:
            patience_count += 1
            print(f"    Patience {patience_count}/{patience}", flush=True)
            if patience_count >= patience:
                print(f"  Early stopping a l'epoch {epoch}.", flush=True)
                break

    print(f"  Duree : {time.time() - t_start:.1f}s", flush=True)
    return train_losses, val_losses, train_accs, val_accs, best_weights


def etape2_cnn(train_loader, val_loader, test_loader):
    print("\n" + SEP)
    print("  ETAPE 2 -- CNN Simple (from scratch)")
    print(SEP)

    model = SimpleCNN(num_classes=C.NUM_CLASSES).to(C.DEVICE)
    print(f"  Parametres : {sum(p.numel() for p in model.parameters()):,}", flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR_CNN)

    tl, vl, ta, va, best_w = _training_loop(
        model, train_loader, val_loader, criterion, optimizer,
        num_epochs=C.EPOCHS, patience=C.PATIENCE, label="CNN Simple"
    )

    model.load_state_dict(best_w)
    torch.save(best_w, C.OUTPUT_DIR / "cnn_best.pt")

    _, train_acc, _, _      = _evaluate(model, train_loader, criterion)
    _, val_acc,   _, _      = _evaluate(model, val_loader,   criterion)
    _, test_acc, y_pred, y_true = _evaluate(model, test_loader, criterion)

    print(f"\n  Train Accuracy : {train_acc * 100:.2f}%", flush=True)
    print(f"  Val   Accuracy : {val_acc   * 100:.2f}%", flush=True)
    print(f"  Test  Accuracy : {test_acc  * 100:.2f}%", flush=True)

    plot_training_curves(tl, vl, ta, va,
                         title    = "CNN Simple -- Courbes d'entrainement",
                         filename = "cnn_training_curves.png")
    plot_confusion_matrix(y_true, y_pred,
                          title    = "CNN Simple -- Matrice de Confusion",
                          filename = "cnn_confusion_matrix.png")

    return {"train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc}


# ==============================================================================
#  ETAPE 3 -- ResNet18 Fine-tuning (Transfer Learning)
# ==============================================================================
def etape3_resnet(train_loader, val_loader, test_loader):
    print("\n" + SEP)
    print("  ETAPE 3 -- ResNet18 Fine-tuning (Transfer Learning)")
    print(SEP)
    print("  Phase 1 : on gele le backbone, on entraine seulement la FC finale.")
    print("  Phase 2 : on affine tout le reseau avec un lr faible.")

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, C.NUM_CLASSES)
    model    = model.to(C.DEVICE)
    n_total  = sum(p.numel() for p in model.parameters())
    print(f"  Parametres totaux : {n_total:,}", flush=True)

    criterion = nn.CrossEntropyLoss()

    # Phase 1 : backbone gele, seule la FC est entrainee
    print("\n  -- Phase 1 : Feature Extraction --", flush=True)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parametres entrainables : {n_train:,} / {n_total:,}", flush=True)

    opt_p1 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=C.PHASE1_LR
    )
    tl1, vl1, ta1, va1, best_w1 = _training_loop(
        model, train_loader, val_loader, criterion, opt_p1,
        num_epochs=C.PHASE1_EPOCHS, patience=C.PATIENCE, label="Phase 1"
    )
    model.load_state_dict(best_w1)

    # Phase 2 : tout le reseau degelé, lr faible
    print("\n  -- Phase 2 : Fine-tuning complet --", flush=True)
    for param in model.parameters():
        param.requires_grad = True

    opt_p2 = torch.optim.Adam(model.parameters(), lr=C.PHASE2_LR)
    tl2, vl2, ta2, va2, best_w2 = _training_loop(
        model, train_loader, val_loader, criterion, opt_p2,
        num_epochs=C.PHASE2_EPOCHS, patience=C.PATIENCE, label="Phase 2"
    )
    model.load_state_dict(best_w2)
    torch.save(best_w2, C.OUTPUT_DIR / "resnet18_best.pt")

    _, train_acc, _, _          = _evaluate(model, train_loader, criterion)
    _, val_acc,   _, _          = _evaluate(model, val_loader,   criterion)
    _, test_acc, y_pred, y_true = _evaluate(model, test_loader,  criterion)

    print(f"\n  Train Accuracy : {train_acc * 100:.2f}%", flush=True)
    print(f"  Val   Accuracy : {val_acc   * 100:.2f}%", flush=True)
    print(f"  Test  Accuracy : {test_acc  * 100:.2f}%", flush=True)

    plot_training_curves(
        tl1 + tl2, vl1 + vl2, ta1 + ta2, va1 + va2,
        title    = "ResNet18 Fine-tuning -- Courbes d'entrainement (Phase 1 + Phase 2)",
        filename = "resnet18_training_curves.png",
    )
    plot_confusion_matrix(y_true, y_pred,
                          title    = "ResNet18 Fine-tuning -- Matrice de Confusion",
                          filename = "resnet18_confusion_matrix.png")

    return {"train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc}


# ==============================================================================
if __name__ == "__main__":
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    print(f"\n  Device : {C.DEVICE}  |  Output : {C.OUTPUT_DIR}")
    print(f"  Dataset : {C.DATA_DIR}")

    # Etape 1 -- RF (chargement uniquement)
    rf_metrics = etape1_random_forest()

    # Etape 2 & 3 -- CNN et ResNet partagent les memes dataloaders
    train_loader, val_loader, test_loader = get_dataloaders()
    cnn_metrics    = etape2_cnn(train_loader, val_loader, test_loader)
    resnet_metrics = etape3_resnet(train_loader, val_loader, test_loader)

    # Resume final
    all_results = {}
    if rf_metrics:
        all_results["Random Forest"] = rf_metrics
    all_results["CNN Simple"]          = cnn_metrics
    all_results["ResNet18 Finetuning"] = resnet_metrics

    print("\n" + SEP)
    print("  RESUME FINAL")
    print(SEP)
    print_summary_table(all_results)

    # Sauvegarde JSON des resultats
    results_path = C.OUTPUT_DIR / "all_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Resultats sauvegardes : {results_path}", flush=True)
    print(f"  Graphiques dans       : {C.OUTPUT_DIR}", flush=True)
