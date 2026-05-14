import os
import sys
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import freshness.config as C


class BananaDataset(Dataset):

    def __init__(self, samples, transform=None):
        self.samples   = samples      # liste de (chemin, label)
        self.transform = transform
        self.classes   = C.CLASSES

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def _collect_samples():
    # Collecte toutes les images (dataset original + images internet)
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
    return samples


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((C.IMG_SIZE, C.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=C.MEAN, std=C.STD),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((C.IMG_SIZE, C.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=C.MEAN, std=C.STD),
    ])


def get_vae_transform(img_size=C.VAE_IMG_SIZE):
    # Pas de normalisation ImageNet pour le VAE, on veut des pixels dans [0, 1]
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])


def _stratified_split(samples):
    # Split stratifie pour garder la meme proportion fresh/spoiled dans chaque partie
    paths  = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    test_size = C.VAL_RATIO + C.TEST_RATIO
    p_train, p_temp, l_train, l_temp = train_test_split(
        paths, labels, test_size=test_size, stratify=labels, random_state=C.SEED
    )
    val_frac = C.VAL_RATIO / test_size
    p_val, p_test, l_val, l_test = train_test_split(
        p_temp, l_temp, test_size=1 - val_frac, stratify=l_temp, random_state=C.SEED
    )
    return (
        list(zip(p_train, l_train)),
        list(zip(p_val,   l_val)),
        list(zip(p_test,  l_test)),
    )


def get_dataloaders():
    all_samples = _collect_samples()
    train_s, val_s, test_s = _stratified_split(all_samples)

    train_ds = BananaDataset(train_s, get_train_transform())
    val_ds   = BananaDataset(val_s,   get_val_transform())
    test_ds  = BananaDataset(test_s,  get_val_transform())

    kw = dict(batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS, pin_memory=False)
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **kw)

    print(f"Dataset -- train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds)}")
    return train_loader, val_loader, test_loader


def get_vae_dataloaders():
    # Le VAE est entraine uniquement sur les bananes fraiches du train split.
    # On ne doit jamais utiliser les images de val/test pour l'entrainement.
    all_samples = _collect_samples()
    train_s, _, test_s = _stratified_split(all_samples)

    fresh_train = [(p, l) for p, l in train_s if l == 0]

    vae_tf  = get_vae_transform()
    test_tf = transforms.Compose([
        transforms.Resize((C.VAE_IMG_SIZE, C.VAE_IMG_SIZE)),
        transforms.ToTensor(),
    ])

    fresh_ds = BananaDataset(fresh_train, vae_tf)
    test_ds  = BananaDataset(test_s,      test_tf)

    print(f"VAE -- train fresh: {len(fresh_ds)} images | test: {len(test_ds)} images")
    kw = dict(batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS)
    return (
        DataLoader(fresh_ds, shuffle=True,  **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
    )
