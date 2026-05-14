import os
import torch
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "dataset_merged"
OUTPUT_DIR = BASE_DIR / "outputs_classification"
RF_MODEL   = BASE_DIR / "rf_model.joblib"

OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES     = ["banane", "fraise", "tomate"]
NUM_CLASSES = 3

# Taille des images
IMG_SIZE    = 224   # CNN et ResNet
IMG_SIZE_RF = 32    # Random Forest (pixels aplatis en vecteur)

# Normalisation ImageNet
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Splits
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED = 42

# Entrainement CNN
BATCH_SIZE   = 32
NUM_WORKERS  = 0          # 0 obligatoire sur Windows
EPOCHS       = 20
PATIENCE     = 5
LR_CNN       = 1e-3

# Entrainement ResNet (2 phases)
PHASE1_EPOCHS = 5
PHASE1_LR     = 1e-3     # seule la FC est entrainee, lr standard
PHASE2_EPOCHS = 15
PHASE2_LR     = 1e-4     # tout le reseau degelé, lr faible pour eviter le catastrophic forgetting

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
