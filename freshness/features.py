# Extraction de features pour le Random Forest.
# On utilise 3 types de features :
#   1. Histogramme HSV  -- la couleur est le signal le plus important
#   2. HOG              -- capture les contours et la texture
#   3. LBP              -- capture les petits motifs locaux (taches, moisissures)

import os
import sys
import numpy as np
import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import freshness.config as C

try:
    from skimage.feature import hog as sk_hog, local_binary_pattern
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


def _hsv_histogram(img_rgb, bins=32):
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    feats = []
    for ch in range(3):
        h, _ = np.histogram(img_hsv[:, :, ch], bins=bins, range=(0, 256))
        feats.append(h / (h.sum() + 1e-8))
    return np.concatenate(feats)


def _rgb_histogram(img_rgb, bins=32):
    feats = []
    for ch in range(3):
        h, _ = np.histogram(img_rgb[:, :, ch], bins=bins, range=(0, 256))
        feats.append(h / (h.sum() + 1e-8))
    return np.concatenate(feats)


def _hog_features(img_rgb, img_size=64):
    small = cv2.resize(img_rgb, (img_size, img_size))
    gray  = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if SKIMAGE_AVAILABLE:
        return sk_hog(gray, orientations=8, pixels_per_cell=(8, 8),
                      cells_per_block=(2, 2), feature_vector=True)
    # Fallback si skimage n'est pas installe
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    h, _ = np.histogram(mag.ravel(), bins=64, range=(0, 256))
    return h / (h.sum() + 1e-8)


def _lbp_features(img_rgb, radius=3, n_points=24, img_size=64):
    small = cv2.resize(img_rgb, (img_size, img_size))
    gray  = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if SKIMAGE_AVAILABLE:
        lbp   = local_binary_pattern(gray, n_points, radius, method="uniform")
        n_bins = n_points + 2
        h, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        return h / (h.sum() + 1e-8)
    # Fallback : variance par blocs
    h, w  = gray.shape
    block = img_size // 8
    variances = []
    for r in range(0, h - block + 1, block):
        for c in range(0, w - block + 1, block):
            variances.append(gray[r:r+block, c:c+block].var())
    return np.array(variances) / (np.max(variances) + 1e-8)


def extract_features(img_path, img_size=224):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Image illisible : {img_path}")
    img_rgb = cv2.cvtColor(cv2.resize(img, (img_size, img_size)), cv2.COLOR_BGR2RGB)
    return np.concatenate([
        _hsv_histogram(img_rgb),
        _rgb_histogram(img_rgb),
        _hog_features(img_rgb),
        _lbp_features(img_rgb),
    ])


def build_feature_matrix():
    # Cache pour ne pas recalculer a chaque fois
    cache_x = os.path.join(C.OUTPUT_DIR, "features_X.npy")
    cache_y = os.path.join(C.OUTPUT_DIR, "features_y.npy")

    if os.path.exists(cache_x) and os.path.exists(cache_y):
        print("  [features] Cache trouve, chargement...")
        return np.load(cache_x), np.load(cache_y)

    ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    sources = [
        (C.FRESH_DIR,            0),
        (C.SPOILED_DIR,          1),
        (C.FRESH_INTERNET_DIR,   0),
        (C.SPOILED_INTERNET_DIR, 1),
    ]
    samples = []
    for folder, label in sources:
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith(ext):
                samples.append((os.path.join(folder, fname), label))

    X, y = [], []
    print(f"  [features] Extraction sur {len(samples)} images...")
    for path, label in tqdm(samples, ncols=70):
        try:
            X.append(extract_features(path))
            y.append(label)
        except Exception as e:
            print(f"  Erreur {path}: {e}")

    X, y = np.array(X), np.array(y)
    np.save(cache_x, X)
    np.save(cache_y, y)
    return X, y
