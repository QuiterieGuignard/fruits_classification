# GradCAM sur le ResNet18 finetune.
# Principe : on calcule le gradient du score de la classe predite par rapport
# aux feature maps de la derniere couche conv (layer4). Les zones ou le gradient
# est fort = zones qui ont le plus contribue a la decision.
# On superpose une heatmap coloree sur l'image + des numeros sur les 3 zones les plus importantes.

import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from scipy.ndimage import label as scipy_label, maximum_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import classification.config as C


# ──────────────────────────────────────────────────────────────────────────────
# GradCAM : hooks forward/backward pour capturer activations et gradients
# ──────────────────────────────────────────────────────────────────────────────
class GradCAM:

    def __init__(self, model, target_layer):
        self.model       = model
        self.activations = None
        self.gradients   = None
        self._fwd = target_layer.register_forward_hook(self._save_act)
        self._bwd = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, input, output):
        self.activations = output.detach()

    def _save_grad(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def compute(self, img_tensor, class_idx=None):
        self.model.eval()
        logits = self.model(img_tensor)
        probs  = torch.softmax(logits, dim=1)[0]

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Poids alpha_k = moyenne spatiale des gradients par filtre
        alphas = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Combinaison ponderee + ReLU (on garde seulement ce qui contribue positivement)
        cam = (alphas * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        # Normalisation et redimensionnement 7x7 -> 224x224
        if cam.max() > 0:
            cam = cam / cam.max()
        cam = np.array(Image.fromarray(cam).resize(
            (C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR
        ))
        return cam, class_idx, probs.cpu().detach().numpy()

    def remove_hooks(self):
        self._fwd.remove()
        self._bwd.remove()


def _denormalize(tensor):
    # Annule la normalisation ImageNet pour affichage
    mean = np.array(C.MEAN)
    std  = np.array(C.STD)
    img  = tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    img  = np.clip(img * std + mean, 0, 1)
    return (img * 255).astype(np.uint8)


def _find_top_zones(cam, n=3, threshold=0.5):
    # Trouve les N centres des zones les plus activees dans la heatmap
    # Utilise un maximum local pour eviter de prendre des points trop proches
    local_max = maximum_filter(cam, size=30)
    peaks     = (cam == local_max) & (cam >= threshold)
    ys, xs    = np.where(peaks)
    if len(ys) == 0:
        # Fallback : top N pixels
        flat_idx = np.argsort(cam.ravel())[::-1][:n]
        ys, xs = np.unravel_index(flat_idx, cam.shape)
    else:
        # Trier par intensite decroissante, garder les N premiers
        intensities = cam[ys, xs]
        order = np.argsort(intensities)[::-1]
        ys, xs = ys[order], xs[order]
        # Deduplication : exclure les points trop proches (distance min 30px)
        kept_y, kept_x = [ys[0]], [xs[0]]
        for y, x in zip(ys[1:], xs[1:]):
            if all(abs(y - ky) > 30 or abs(x - kx) > 30 for ky, kx in zip(kept_y, kept_x)):
                kept_y.append(y)
                kept_x.append(x)
            if len(kept_y) == n:
                break
        ys, xs = np.array(kept_y), np.array(kept_x)
    return list(zip(ys[:n].tolist(), xs[:n].tolist()))


def run_gradcam_on_folder(test_dir, output_path):
    # Charge le ResNet finetune
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, C.NUM_CLASSES)
    model.load_state_dict(torch.load(str(C.OUTPUT_DIR / "resnet18_best.pt"), map_location="cpu"))
    model.to(C.DEVICE)

    gradcam = GradCAM(model, model.layer4)

    tf = T.Compose([
        T.Resize((C.IMG_SIZE, C.IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=C.MEAN, std=C.STD),
    ])

    sorted_classes = sorted(C.CLASSES)

    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    images = sorted([p for p in Path(test_dir).iterdir() if p.suffix.lower() in exts])
    print(f"{len(images)} images trouvees dans {test_dir}", flush=True)

    cols = 3
    valid_images = []
    for img_path in images:
        try:
            Image.open(img_path).verify()
            valid_images.append(img_path)
        except Exception:
            print(f"  Image ignoree (format non lisible) : {img_path.name}", flush=True)
    images = valid_images
    n      = len(images)
    rows   = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 4, rows * 4.5))
    axes = axes.reshape(rows, cols * 2)

    for i, img_path in enumerate(images):
        row = i // cols
        c0  = (i % cols) * 2
        c1  = c0 + 1

        pil_img    = Image.open(img_path).convert("RGB")
        img_tensor = tf(pil_img).unsqueeze(0).to(C.DEVICE)

        cam, pred_idx, probs = gradcam.compute(img_tensor)
        pred   = sorted_classes[pred_idx]
        conf   = probs[pred_idx] * 100
        img_np = _denormalize(img_tensor)

        # Heatmap coloree superposee
        heatmap = plt.cm.jet(cam)[:, :, :3]
        heatmap = (heatmap * 255).astype(np.uint8)
        overlay = (0.45 * img_np + 0.55 * heatmap).astype(np.uint8)

        # Zones les plus importantes (top 3)
        zones = _find_top_zones(cam, n=3, threshold=0.5)

        # Col gauche : image originale
        axes[row, c0].imshow(img_np)
        axes[row, c0].set_title(f"{img_path.name}", fontsize=8, color="gray")
        axes[row, c0].axis("off")

        # Col droite : heatmap
        axes[row, c1].imshow(overlay)
        bar = " | ".join(f"{sorted_classes[j]}:{probs[j]*100:.0f}%" for j in range(3))
        axes[row, c1].set_title(
            f"Predit : {pred.upper()} ({conf:.0f}%)\n{bar}",
            fontsize=9, fontweight="bold", color="navy"
        )
        axes[row, c1].axis("off")

    # Cacher les axes vides
    for i in range(len(images), rows * cols):
        row = i // cols
        c0  = (i % cols) * 2
        axes[row, c0].axis("off")
        axes[row, c0 + 1].axis("off")

    fig.suptitle(
        "GradCAM -- ResNet18   |   Image originale + heatmap avec zones numerotees\n"
        "Rouge/jaune = zones les plus importantes pour la decision   |   1 = zone principale",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=120, bbox_inches="tight")
    plt.close()
    gradcam.remove_hooks()
    print(f"Sauvegarde : {output_path}", flush=True)
