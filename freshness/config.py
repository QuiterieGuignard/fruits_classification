import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset_original")

FRESH_DIR   = os.path.join(DATA_DIR, "fresh banana")
SPOILED_DIR = os.path.join(DATA_DIR, "spoiled banana")

# Images supplementaires trouvees sur internet
FRESH_INTERNET_DIR   = os.path.join(BASE_DIR, "fresh banana internet")
SPOILED_INTERNET_DIR = os.path.join(BASE_DIR, "spoiled banana internet")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_freshness")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES     = ["fresh", "spoiled"]
NUM_CLASSES = 2

# Parametres images
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Le VAE travaille sur des images plus petites pour aller plus vite
VAE_IMG_SIZE = 64

# Decoupage du dataset
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED = 42

# Hyperparametres d'entrainement
BATCH_SIZE    = 32
NUM_WORKERS   = 0          # 0 obligatoire sur Windows
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
EPOCHS        = 40
PATIENCE      = 8          # early stopping

# Hyperparametres VAE
LATENT_DIM = 128
VAE_EPOCHS = 50
VAE_LR     = 1e-3
VAE_BETA   = 1.0           # poids du terme KL dans la loss ELBO

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
