"""
Scraping de bananes depuis Bing.
Produit deux dossiers a verifier avant fusion avec le dataset existant :
  - fresh banana internet/
  - spoiled banana internet/

Usage :
    python scraping.py
"""
import os
import shutil
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

from bing_image_downloader import downloader

LIMIT = 150   # images par classe

CLASSES = {
    "fresh banana internet":   "fresh yellow banana fruit",
    "spoiled banana internet":  "rotten spoiled banana fruit",
}

TMP = "scraping_tmp"

for folder_name, query in CLASSES.items():
    print(f"\nTelechargement : {folder_name}...")

    downloader.download(
        query,
        limit=LIMIT,
        output_dir=TMP,
        adult_filter_off=False,
        force_replace=False,
        timeout=60,
    )

    # Aplatir dans le dossier final (sans sous-dossier)
    os.makedirs(folder_name, exist_ok=True)
    src_folder = os.path.join(TMP, query)
    if os.path.exists(src_folder):
        for fname in os.listdir(src_folder):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                shutil.move(os.path.join(src_folder, fname),
                            os.path.join(folder_name, fname))

    print(f"  -> {len(os.listdir(folder_name))} images dans '{folder_name}/'")

# Nettoyage
if os.path.exists(TMP):
    shutil.rmtree(TMP)

print("\nVerifiez les deux dossiers, supprimez les images incorrectes,")
print("puis copiez dans dataset_original/fresh banana/ et spoiled banana/")
