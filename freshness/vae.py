# VAE (Variational Autoencoder) pour detecter les bananes abimees.
#
# Idee : on entraine le VAE uniquement sur des bananes fraiches.
# Il apprend a bien les reconstruire. Quand on lui donne une banane abimee,
# l'erreur de reconstruction est plus grande -> ca devient notre score d'anomalie.
# On choisit le seuil optimal avec le critere de Youden sur la courbe ROC.

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import freshness.config as C

S = C.VAE_IMG_SIZE   # taille des images (64 par defaut)


class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        # 64 -> 32 -> 16 -> 8 -> 4
        self.conv = nn.Sequential(
            nn.Conv2d(3,   32,  4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32,  64,  4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64,  128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        )
        flat = 256 * (S // 16) * (S // 16)
        self.fc_mu     = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self._flat = 256 * (S // 16) * (S // 16)
        self.fc = nn.Linear(latent_dim, self._flat)
        # 4 -> 8 -> 16 -> 32 -> 64
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128,  64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64,   32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32,    3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, S // 16, S // 16)
        return self.deconv(h)


class BananaVAE(nn.Module):
    def __init__(self, latent_dim=C.LATENT_DIM):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def reparameterize(self, mu, logvar):
        # Astuce de reparametrisation pour pouvoir faire la backprop
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu   # en inference on prend juste la moyenne

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def reconstruction_error(self, x):
        # MSE par image, utilisee comme score d'anomalie
        self.eval()
        x_hat, _, _ = self(x)
        err = F.mse_loss(x_hat, x, reduction="none").mean(dim=(1, 2, 3))
        return err.cpu().numpy()


def elbo_loss(x_hat, x, mu, logvar, beta=C.VAE_BETA):
    # Loss ELBO = reconstruction (MSE) + beta * KL-divergence
    recon = F.mse_loss(x_hat, x, reduction="sum")
    kl    = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl


def train_vae(fresh_loader):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vae = BananaVAE(C.LATENT_DIM).to(C.DEVICE)
    opt = torch.optim.Adam(vae.parameters(), lr=C.VAE_LR)
    ckpt = os.path.join(C.OUTPUT_DIR, "vae_best.pt")

    losses, best = [], float("inf")
    print(f"\n  Entrainement VAE ({C.VAE_EPOCHS} epoques, device={C.DEVICE})...")

    for epoch in range(1, C.VAE_EPOCHS + 1):
        vae.train()
        total = 0.0
        for imgs, _ in fresh_loader:
            imgs = imgs.to(C.DEVICE)
            x_hat, mu, logvar = vae(imgs)
            loss = elbo_loss(x_hat, imgs, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        avg = total / len(fresh_loader.dataset)
        losses.append(avg)
        if avg < best:
            best = avg
            torch.save(vae.state_dict(), ckpt)
        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{C.VAE_EPOCHS}  ELBO: {avg:.4f}")

    vae.load_state_dict(torch.load(ckpt, map_location=C.DEVICE))

    plt.figure(figsize=(7, 4))
    plt.plot(losses)
    plt.title("VAE -- ELBO Loss (entrainement)")
    plt.xlabel("Epoque")
    plt.ylabel("ELBO / image")
    plt.tight_layout()
    plt.savefig(os.path.join(C.OUTPUT_DIR, "vae_loss.png"), dpi=150)
    plt.close()

    return vae


def evaluate_vae(vae, test_loader):
    from sklearn.metrics import (
        roc_curve, auc, accuracy_score,
        precision_score, recall_score, f1_score
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    errors, labels = [], []
    for imgs, lbls in test_loader:
        err = vae.reconstruction_error(imgs.to(C.DEVICE))
        errors.extend(err.tolist())
        labels.extend(lbls.numpy().tolist())

    errors = np.array(errors)
    labels = np.array(labels)

    fpr, tpr, thresholds = roc_curve(labels, errors)
    auc_score = auc(fpr, tpr)

    # Critere de Youden pour choisir le meilleur seuil : max(TPR - FPR)
    best_idx = np.argmax(tpr - fpr)
    best_thr = thresholds[best_idx]
    y_pred   = (errors > best_thr).astype(int)

    metrics = {
        "Accuracy":  accuracy_score(labels, y_pred),
        "Precision": precision_score(labels, y_pred, zero_division=0),
        "Recall":    recall_score(labels, y_pred, zero_division=0),
        "F1":        f1_score(labels, y_pred, zero_division=0),
        "AUC":       auc_score,
    }

    # Histogramme des erreurs de reconstruction
    plt.figure(figsize=(7, 4))
    plt.hist(errors[labels == 0], bins=40, alpha=0.6, label="Fresh",   color="green")
    plt.hist(errors[labels == 1], bins=40, alpha=0.6, label="Spoiled", color="red")
    plt.axvline(best_thr, color="black", linestyle="--", label=f"Seuil={best_thr:.4f}")
    plt.title("VAE -- Distribution des erreurs de reconstruction")
    plt.xlabel("MSE")
    plt.ylabel("Nombre d'images")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(C.OUTPUT_DIR, "vae_reconstruction_errors.png"), dpi=150)
    plt.close()

    return {
        "metrics": metrics,
        "y_pred":  y_pred,
        "y_proba": errors,
        "roc":     (fpr, tpr, auc_score),
        "history": None,
    }
