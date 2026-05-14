import sys
import os
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import classification.config as C


def _collect_samples():
    paths, labels = [], []
    for cls in C.CLASSES:
        cls_dir = C.DATA_DIR / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Dossier introuvable : {cls_dir}")
        seen = set()
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img_path in cls_dir.glob(ext):
                if img_path not in seen:
                    seen.add(img_path)
                    paths.append(img_path)
                    labels.append(cls)
    return paths, labels


def _stratified_split(paths, labels):
    # Split stratifie 70 / 15 / 15
    idx = list(range(len(paths)))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, labels, test_size=0.30, random_state=C.SEED, stratify=labels
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=C.SEED, stratify=y_temp
    )
    return idx_train, idx_val, idx_test, y_train, y_val, y_test


def get_rf_arrays():
    # Retourne (X_train, X_val, X_test, y_train, y_val, y_test, label_encoder)
    # pour le Random Forest. Images aplaties en vecteurs de pixels.
    print("Chargement dataset (mode RF)...", flush=True)

    paths, raw_labels = _collect_samples()
    le = LabelEncoder()
    le.fit(C.CLASSES)

    X_list, y_list = [], []
    for i, (path, label) in enumerate(zip(paths, raw_labels)):
        if i % max(1, len(paths) // 10) == 0:
            print(f"  {i}/{len(paths)} images...", flush=True)
        try:
            img = Image.open(path).convert("RGB")
            img = img.resize((C.IMG_SIZE_RF, C.IMG_SIZE_RF), Image.LANCZOS)
            arr = np.array(img, dtype=np.float32).flatten() / 255.0
            X_list.append(arr)
            y_list.append(le.transform([label])[0])
        except Exception as e:
            print(f"  Image ignoree ({path.name}) : {e}", flush=True)

    X = np.stack(X_list)
    y = np.array(y_list)

    idx_train, idx_val, idx_test, y_train, y_val, y_test = _stratified_split(
        list(range(len(X))), y.tolist()
    )
    print(f"  Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}", flush=True)
    return X[idx_train], X[idx_val], X[idx_test], y[idx_train], y[idx_val], y[idx_test], le


class FruitDataset(Dataset):

    def __init__(self, paths, labels, transform=None):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (C.IMG_SIZE, C.IMG_SIZE), color=0)
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_dataloaders():
    # Retourne (train_loader, val_loader, test_loader) pour CNN et ResNet
    print("Chargement dataset (mode CNN)...", flush=True)

    paths, raw_labels = _collect_samples()
    le = LabelEncoder()
    le.fit(C.CLASSES)
    labels = le.transform(raw_labels).tolist()

    paths_arr = np.array(paths)
    idx_train, idx_val, idx_test, y_train, y_val, y_test = _stratified_split(paths, labels)

    train_tf = T.Compose([
        T.Resize((C.IMG_SIZE, C.IMG_SIZE)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=C.MEAN, std=C.STD),
    ])
    eval_tf = T.Compose([
        T.Resize((C.IMG_SIZE, C.IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=C.MEAN, std=C.STD),
    ])

    train_ds = FruitDataset(paths_arr[idx_train].tolist(), y_train, train_tf)
    val_ds   = FruitDataset(paths_arr[idx_val].tolist(),   y_val,   eval_tf)
    test_ds  = FruitDataset(paths_arr[idx_test].tolist(),  y_test,  eval_tf)

    use_pin = torch.cuda.is_available()
    kw = dict(num_workers=C.NUM_WORKERS, pin_memory=use_pin)

    train_loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True,  drop_last=True, **kw)
    val_loader   = DataLoader(val_ds,   batch_size=C.BATCH_SIZE, shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  batch_size=C.BATCH_SIZE, shuffle=False, **kw)

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}", flush=True)
    return train_loader, val_loader, test_loader
