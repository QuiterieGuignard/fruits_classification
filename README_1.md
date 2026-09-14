# Classification de Fruits et Détection de Maturité — Deep Learning

**Cours :** Applications du Deep Learning
**Sujet :** Classification d'images de fruits et détection de la maturité des bananes
**Dataset :** Construit et agrégé à partir de sources multiples
**Année :** 2025–2026

## Sommaire

- [Introduction](#introduction)
- [Partie I — Classification de fruits](#partie-i--classification-de-fruits)
  - [Dataset et prétraitement](#dataset-et-prétraitement)
  - [Baseline : Random Forest sur pixels bruts](#baseline--random-forest-sur-pixels-bruts)
  - [CNN entraîné from scratch](#cnn-entraîné-from-scratch)
  - [Transfer Learning : ResNet18 fine-tuné](#transfer-learning--resnet18-fine-tuné)
  - [Interprétabilité : Grad-CAM](#interprétabilité--grad-cam)
  - [Synthèse de la Partie I](#synthèse-de-la-partie-i)
- [Partie II — Détection de maturité des bananes](#partie-ii--détection-de-maturité-des-bananes)
  - [Motivation et construction du dataset](#motivation-et-construction-du-dataset)
  - [Approche 1 : Random Forest avec features artisanales](#approche-1--random-forest-avec-features-artisanales)
  - [Approche 2 : VAE comme détecteur d'anomalies](#approche-2--vae-comme-détecteur-danomalies)
  - [Synthèse de la Partie II](#synthèse-de-la-partie-ii)
- [Bilan général et discussion](#bilan-général-et-discussion)
- [Conclusion](#conclusion)
- [Bibliographie](#bibliographie)
- [Annexes](#annexes)

---

## Introduction

Ce projet s'inscrit dans un contexte de vision par ordinateur appliquée à l'agroalimentaire. L'idée de départ était simple : est-il possible d'identifier automatiquement un fruit à partir d'une photo ? Et plus précisément, peut-on aller au-delà de la simple identification et déterminer si ce fruit est encore consommable ?

Le projet s'articule en deux parties qui s'enchaînent naturellement. La **première partie** porte sur la classification multi-classes de trois fruits — banane, fraise et tomate — en comparant des approches de Machine Learning classique et de Deep Learning. Les résultats obtenus nous ont amenés à nous interroger sur la possibilité de pousser l'analyse plus loin : non plus « quel fruit est-ce ? » mais « est-ce que ce fruit est encore bon ? ». C'est l'objet de la **deuxième partie**, centrée sur la détection de la maturité des bananes, qui mobilise une approche Deep Learning plus originale — un Variational Autoencoder (VAE) utilisé comme détecteur d'anomalies.

Ce projet présente plusieurs originalités par rapport à des travaux classiques de classification d'images :

- Le dataset a été construit manuellement par agrégation de sources multiples, incluant du scraping web ;
- La deuxième partie adopte un paradigme non supervisé (le VAE n'a jamais vu d'image de banane abîmée à l'entraînement) ;
- Une analyse d'interprétabilité (Grad-CAM) a été conduite pour comprendre sur quelles régions de l'image le réseau fonde ses décisions.

---

## Partie I — Classification de fruits

### Dataset et prétraitement

#### Constitution du dataset

Le dataset utilisé pour la classification est composé de **6 000 images réparties en trois classes équilibrées** : banane (2 000), fraise (2 000) et tomate (2 000). Les images proviennent d'un dataset public de fruits et légumes, réorganisé pour notre tâche. La parfaite équité entre classes évite d'avoir à gérer un déséquilibre de classes, problème fréquent dans les projets de vision réels.

<p align="center">
  <img src="outputs_classification/fig_dataset_exemples.png" width="85%" alt="Exemples du dataset de classification">
</p>

*Six exemples par classe. Les trois fruits présentent des caractéristiques visuelles assez distinctes : couleur (jaune/rouge/rouge), forme (allongée/ronde/ronde), texture de surface.*

#### Découpage train / val / test

Le découpage est **stratifié 70 % / 15 % / 15 %**, soit 4 200 images d'entraînement, 900 de validation et 900 de test. La stratification garantit que chaque ensemble contient exactement un tiers d'images de chaque classe. Ce découpage est identique pour les trois modèles, ce qui rend les comparaisons de performances équitables.

#### Prétraitement et data augmentation

Toutes les images sont redimensionnées à **224×224 pixels**, taille standard pour les architectures CNN héritées d'ImageNet. Les images sont normalisées avec les statistiques ImageNet (μ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225]).

Sur le train set uniquement, les augmentations suivantes sont appliquées :

- Retournement horizontal aléatoire (p = 0,5) : une banane retournée reste une banane.
- Rotation aléatoire (±15°) : simule des photos prises avec un léger angle.
- ColorJitter (luminosité, contraste, saturation, teinte) : robustesse aux conditions d'éclairage.

Ces augmentations n'ont pas été appliquées à la validation et au test, qui doivent mesurer les performances réelles du modèle sans transformation artificielle.

Pour le **Random Forest**, les images sont redimensionnées à **32×32** et leurs pixels aplatis en vecteur (3 072 features par image), une réduction de dimensionnalité nécessaire car les forêts aléatoires ne traitent pas nativement des images en 2D.

### Baseline : Random Forest sur pixels bruts

#### Modèle

Avant de passer aux réseaux de neurones, on entraîne un **Random Forest** sur les pixels bruts des images redimensionnées à 32×32. Ce choix délibérément simple vise deux objectifs : établir une performance de référence et évaluer la difficulté intrinsèque du problème.

Le modèle consiste en 200 arbres de décision, entraînés avec la méthode bagging (sous-ensembles aléatoires des données et des features à chaque nœud). Un `StandardScaler` est appliqué en amont. La forêt est entraînée en parallèle sur toutes les CPU disponibles.

#### Résultats

| Ensemble | Accuracy |
|---|---|
| Train | 97,36 % |
| Validation | 97,56 % |
| **Test** | **96,89 %** |

*Performances du Random Forest sur les trois ensembles.*

<p align="center">
  <img src="outputs_classification/rf_confusion_matrix.png" width="60%" alt="Matrice de confusion Random Forest">
</p>

*Matrice de confusion du Random Forest sur le test set. Les trois classes sont bien séparées. Les rares erreurs concernent surtout la confusion fraise/tomate, deux fruits rouges ronds.*

Un résultat de **96,89 %** en test avec un simple Random Forest sur des pixels bruts 32×32 est déjà très honorable. Cela indique que les trois fruits sont visuellement suffisamment distincts pour être séparés par un classifieur peu sophistiqué. L'écart train/test est minime (≈0,5 point), signe que le modèle ne sur-apprend pas malgré les 3 072 features.

La principale limite de cette approche est qu'elle traite chaque pixel comme une feature indépendante, sans exploiter la structure spatiale de l'image — ce que les CNN font naturellement.

### CNN entraîné from scratch

#### Architecture

Le CNN simple est composé de **trois blocs convolutifs** suivis d'un **classifieur MLP** :

```
Entree : 3 x 224 x 224
  Bloc 1 : Conv(3->32, 3x3) + BatchNorm + ReLU + MaxPool(2) -> 32 x 112 x 112
  Bloc 2 : Conv(32->64, 3x3) + BatchNorm + ReLU + MaxPool(2) -> 64 x 56 x 56
  Bloc 3 : Conv(64->128, 3x3) + BatchNorm + ReLU + MaxPool(2) -> 128 x 28 x 28
  Flatten -> 100 352
  FC(100352 -> 256) + ReLU + Dropout(0.5) + FC(256 -> 3)
```

Ce choix architectural est intentionnellement modeste : on double le nombre de filtres à chaque bloc (32 → 64 → 128) tout en réduisant la résolution spatiale de moitié à chaque MaxPool. Le **BatchNorm** après chaque convolution stabilise l'entraînement et joue un rôle de régularisation. Le **Dropout(0,5)** dans le classifieur est la principale défense contre le sur-apprentissage.

Au total, ce modèle comporte environ **26 millions de paramètres**.

#### Entraînement

L'optimiseur utilisé est **Adam** avec un taux d'apprentissage de 10⁻³. La **Cross-Entropy Loss** est utilisée comme fonction de coût. Un **early stopping** avec patience = 5 interrompt l'entraînement si la val accuracy ne s'améliore pas pendant 5 époques consécutives.

#### Résultats

| Ensemble | Accuracy |
|---|---|
| Train | 94,90 % |
| Validation | 96,22 % |
| **Test** | **94,11 %** |

*Performances du CNN Simple sur les trois ensembles.*

<p align="center">
  <img src="outputs_classification/cnn_training_curves.png" width="85%" alt="Courbes d'entraînement CNN">
</p>

*Courbes de loss et d'accuracy du CNN. La convergence est régulière ; l'early stopping a interrompu l'entraînement avant le nombre d'époques maximum.*

<p align="center">
  <img src="outputs_classification/cnn_confusion_matrix.png" width="60%" alt="Matrice de confusion CNN">
</p>

*Matrice de confusion du CNN Simple. Les erreurs se concentrent sur la classe fraise, souvent confondue avec la tomate (même couleur rouge, même forme arrondie).*

Le CNN obtient **94,11 %** en test, soit 2,8 points de moins que le Random Forest. Le CNN est entraîné depuis zéro sur un dataset relativement petit (4 200 images), ce qui ne lui laisse pas toujours le temps d'apprendre des features généralisables. L'analyse des courbes montre que la val accuracy stagne rapidement autour de 96 %, signe d'un léger sur-apprentissage que le Dropout ne compense pas entièrement.

### Transfer Learning : ResNet18 fine-tuné

#### Principe du transfer learning

L'idée du **transfer learning** est de partir d'un réseau déjà entraîné sur une grande tâche (ici ImageNet, 1,2 million d'images, 1 000 classes) et de l'adapter à notre problème. Les premières couches apprennent des détecteurs génériques (bords, textures, couleurs) qui se transfèrent directement à presque n'importe quelle tâche de vision par ordinateur.

On utilise **ResNet18** [[He et al., 2016]](#bibliographie), un réseau à 11 millions de paramètres basé sur des blocs résiduels (connexions *skip*) qui résolvent le problème du gradient qui disparaît dans les réseaux profonds.

#### Stratégie de fine-tuning en deux phases

**Phase 1 — Feature extraction (5 époques)** : on gèle tous les paramètres du backbone et on entraîne uniquement la dernière couche FC (remplacée par `Linear(512→3)`). Les features ImageNet sont conservées, seule la tête de classification est adaptée. Paramètres entraînables : 1 539.

**Phase 2 — Fine-tuning complet (15 époques max)** : on dégèle l'ensemble du réseau et on continue avec un taux d'apprentissage **dix fois plus faible** (10⁻⁴ au lieu de 10⁻³). Ce lr réduit permet de micro-ajuster les features pré-apprises sans les écraser — phénomène appelé *catastrophic forgetting*.

#### Résultats

| Ensemble | Accuracy |
|---|---|
| Train | 99,98 % |
| Validation | 100,00 % |
| **Test** | **99,89 %** |

*Performances du ResNet18 fine-tuné sur les trois ensembles.*

<p align="center">
  <img src="outputs_classification/resnet18_training_curves.png" width="85%" alt="Courbes d'entraînement ResNet18">
</p>

*Courbes d'entraînement du ResNet18 (Phase 1 + Phase 2 concaténées). La Phase 1 converge rapidement ; la Phase 2 affine progressivement les performances jusqu'à atteindre 100 % en validation.*

<p align="center">
  <img src="outputs_classification/resnet18_confusion_matrix.png" width="60%" alt="Matrice de confusion ResNet18">
</p>

*Matrice de confusion du ResNet18. Seulement 1 erreur sur 900 images de test : une tomate classée comme banane.*

Le ResNet18 atteint **99,89 %** en test — une seule erreur sur 900 images. Ce résultat illustre la puissance du transfer learning sur des datasets de taille modérée. La val accuracy à 100 % n'est pas du sur-apprentissage, mais une généralisation réelle confirmée par le test set quasi-parfait.

### Interprétabilité : Grad-CAM

#### Principe

**Grad-CAM** [[Selvaraju et al., 2017]](#bibliographie) produit une carte de chaleur indiquant les régions de l'image les plus influentes dans la décision du réseau. Pour chaque filtre *k*, on calcule son importance α<sub>k</sub> comme la moyenne spatiale des gradients du score de la classe prédite par rapport aux feature maps de la dernière couche convolutive (layer4, taille 7×7×512), puis :

$$
L^{\text{Grad-CAM}} = \text{ReLU}\!\left(\sum_k \alpha_k \cdot F_k\right)
$$

La carte résultante (7×7) est redimensionnée à 224×224 et superposée à l'image originale.

#### Résultats

<p align="center">
  <img src="outputs_classification/gradcam_test_images.png" width="100%" alt="Grad-CAM sur images de test">
</p>

*Grad-CAM appliqué au ResNet18. Pour chaque image : original (gauche) et heatmap superposée (droite). Rouge/jaune = régions très discriminantes, bleu = régions ignorées.*

L'analyse des cartes Grad-CAM révèle des comportements cohérents et interprétables :

- Sur les **bananes** : le réseau se concentre sur la courbure caractéristique et les extrémités.
- Sur les **tomates** : l'activation se concentre au centre du fruit, sur la forme ronde et la couleur rouge uniforme.
- Sur les **fraises** : le réseau regarde les akènes (petits grains en surface) et le calice vert — des détails texturaux qui distinguent la fraise de la tomate.

Ces observations confirment que le réseau n'utilise pas d'artefacts parasites (arrière-plan, étiquette) mais bien les caractéristiques visuelles réelles des fruits.

### Synthèse de la Partie I

| Modèle | Train | Val | Test | Paramètres |
|---|---|---|---|---|
| Random Forest (pixels 32×32) | 97,36 % | 97,56 % | 96,89 % | — |
| CNN Simple (from scratch) | 94,90 % | 96,22 % | 94,11 % | ≈26 M |
| ResNet18 Fine-tuning | 99,98 % | 100,00 % | **99,89 %** | 11 M |

*Comparaison des trois modèles de classification de fruits.*

Le Random Forest surprend par sa solidité : sans aucune connaissance a priori sur la structure spatiale des images, il obtient de meilleures performances que le CNN from scratch. Le CNN est le moins performant : apprendre des features discriminantes depuis zéro nécessite en général plus de données. Le ResNet18 domine largement grâce au transfer learning : le gain de +5,8 points par rapport au CNN from scratch illustre parfaitement l'intérêt des features pré-apprises.

---

## Partie II — Détection de maturité des bananes

### Motivation et construction du dataset

#### De la classification à la détection de maturité

Les résultats de la Partie I ont montré que distinguer une banane d'une fraise ou d'une tomate est un problème relativement simple. Une question naturellement plus intéressante — et plus utile en pratique — est : **est-ce que cette banane est encore fraîche, ou est-elle abîmée ?**

Ce problème présente plusieurs difficultés supplémentaires. Contrairement à la distinction banane/fraise/tomate (formes et couleurs très différentes), la frontière entre une banane fraîche et une banane abîmée est continue et ambiguë.

#### Construction du dataset

Le dataset de fraîcheur a été construit par agrégation de deux sources :

- **Dataset primaire** : 2 000 images (1 000 fraîches + 1 000 abîmées) issues du même dataset public que la Partie I, déjà labellisées.
- **Scraping web** : 92 images supplémentaires téléchargées via Bing Image Search, vérifiées manuellement avant intégration.

| Classe | Dataset primaire | Scrapées | Total |
|---|---|---|---|
| Fraîche | 1 000 | 45 | **1 045** |
| Abîmée | 1 000 | 47 | **1 047** |
| **Total** | **2 000** | **92** | **2 092** |

*Composition du dataset de détection de maturité.*

Le dataset est quasi-parfaitement équilibré (50,1 % / 49,9 %).

<p align="center">
  <img src="outputs_freshness/rapport_fig5_dataset.png" width="70%" alt="Répartition du dataset de fraîcheur">
</p>

*Répartition des images par classe et par ensemble (train/val/test). Le découpage 70/15/15 est stratifié.*

#### Exploration visuelle

<p align="center">
  <img src="outputs_freshness/rapport_fig1_exemples.png" width="85%" alt="Exemples bananes fraîches vs abîmées">
</p>

*Cinq exemples par classe. Les bananes abîmées présentent des taches brunes à noires, une texture plus froissée et une couleur globalement plus sombre.*

Le split utilisé est **70 % / 15 % / 15 %** (train / validation / test), stratifié : 1 464 images d'entraînement, 314 de validation et 314 de test. Pour le VAE spécifiquement, le train set se réduit aux **731 images fraîches du split d'entraînement** uniquement — le VAE étant un détecteur d'anomalies, il est entraîné exclusivement sur des bananes fraîches et ne voit jamais d'image abîmée durant l'apprentissage (voir [Approche 2 : VAE](#approche-2--vae-comme-détecteur-danomalies)).

### Approche 1 : Random Forest avec features artisanales

#### Extraction de features

Plutôt que d'utiliser les pixels bruts, on extrait des **features artisanales** conçues pour capturer les signaux visuels pertinents. Chaque image est transformée en un vecteur de **1 786 dimensions** combinant trois descripteurs :

**Histogramme HSV (96 dimensions)** — L'espace colorimétrique HSV est particulièrement adapté car il sépare la teinte de la luminosité. Un histogramme de 32 bins par canal est calculé. Le canal Hue est le plus discriminant : les bananes fraîches sont concentrées autour de H ≈ 30 (jaune), les abîmées vers H ≈ 0–15 (brun). Un histogramme RGB complémentaire (96 dimensions) est également ajouté.

<p align="center">
  <img src="outputs_freshness/rapport_fig2_hsv.png" width="75%" alt="Distribution du canal Hue">
</p>

*Distribution du canal Hue pour 200 images de chaque classe. Le pic jaune des bananes fraîches (H ≈ 20–40) est clairement séparé de la distribution étalée des bananes abîmées.*

**HOG — Histogram of Oriented Gradients (≈1 568 dimensions)** — Ce descripteur capture la texture et les contours en calculant l'histogramme des orientations des gradients locaux sur une grille de cellules 8×8.

**LBP — Local Binary Patterns (26 dimensions)** — Encode la texture locale en comparant chaque pixel à ses voisins. Particulièrement sensible aux taches et motifs de surface.

#### Importance des features

<p align="center">
  <img src="outputs_freshness/rapport_fig3_feature_importance.png" width="70%" alt="Importance des features">
</p>

*Importance totale (somme des Gini) par groupe de features. La couleur (HSV) domine largement, confirmant l'intuition initiale.*

#### Résultats

| Métrique | Valeur |
|---|---|
| Accuracy | **98,73 %** |
| Precision | 97,52 % |
| Recall | **100,00 %** |
| F1-score | 98,74 % |
| AUC-ROC | **0,9997** |

*Performances du Random Forest (features artisanales) sur le test set.*

Un **Recall de 100 %** signifie qu'aucune banane abîmée n'a été manquée — propriété essentielle dans un contexte de contrôle qualité alimentaire. L'AUC de 0,9997 confirme une quasi-séparabilité parfaite. La maturité d'une banane est quasi-intégralement encodée dans sa couleur.

### Approche 2 : VAE comme détecteur d'anomalies

#### Motivation : l'apprentissage non supervisé

Face à un Random Forest déjà à 98,7 %, la valeur ajoutée du Deep Learning réside dans un **paradigme d'apprentissage radicalement différent**. Dans un contexte industriel réel, il est souvent difficile de constituer un dataset d'images abîmées : les défauts sont rares, peu standardisés, et coûteux à étiqueter. Le **VAE** répond à cette contrainte en apprenant uniquement sur des bananes fraîches et en détectant les bananes abîmées comme des anomalies.

#### Rappel théorique

Un VAE [[Kingma & Welling, 2013]](#bibliographie) apprend une distribution probabiliste sur les données en compressant les images dans un espace latent gaussien, puis en les reconstruisant. La fonction de coût est l'**Evidence Lower Bound (ELBO)** :

$$
\mathcal{L}_{\text{ELBO}} = \underbrace{\mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right]}_{\text{reconstruction (MSE)}} - \underbrace{\beta \cdot D_{\mathrm{KL}}\!\left(q_\phi(z|x) \,\|\, \mathcal{N}(0, I)\right)}_{\text{régularisation}}
$$

Le **terme de reconstruction** force le modèle à reproduire fidèlement l'image d'entrée. Le **terme KL** force la distribution latente à rester proche d'une gaussienne standard, empêchant le modèle de simplement mémoriser les exemples.

La **reparameterization trick** (z = μ + ε·σ, ε ~ 𝒩(0,1)) est la clé technique qui rend possible la rétropropagation à travers une opération d'échantillonnage stochastique.

#### Architecture

<p align="center">
  <img src="outputs_freshness/rapport_fig4_vae_architecture.png" width="75%" alt="Architecture du VAE">
</p>

*Architecture du VAE. L'encodeur convolutif compresse l'image 64×64 vers un espace latent de 128 dimensions ; le décodeur reconstruit l'image pixel par pixel.*

Les images sont traitées à **64×64 pixels**. L'**encodeur** : quatre blocs Conv2d(stride=2) + LeakyReLU compressent progressivement l'image (64→32→16→8→4), suivis de deux couches FC qui produisent μ ∈ ℝ¹²⁸ et log σ² ∈ ℝ¹²⁸. Le **décodeur** est symétrique, avec des couches ConvTranspose2d(stride=2) + ReLU. La couche finale utilise une **Sigmoid** pour forcer les sorties dans [0,1].

#### Protocole d'entraînement

Le VAE est entraîné **uniquement sur les 731 images fraîches du split d'entraînement**. Utiliser toutes les 1 045 images fraîches disponibles constituerait une fuite de données (*data leakage*), car certaines images du test set auraient influencé l'entraînement.

<p align="center">
  <img src="outputs_freshness/vae_loss.png" width="70%" alt="Loss ELBO du VAE">
</p>

*Évolution de la loss ELBO durant l'entraînement. La décroissance régulière de ≈439 à ≈95 par image confirme la convergence stable du modèle.*

#### Détection d'anomalies

Une fois entraîné, le VAE est utilisé comme **détecteur** : pour chaque image du test set, on calcule l'erreur de reconstruction MSE. L'hypothèse est que :

- Une **banane fraîche** → faible erreur : le VAE l'a apprise, il la reconstruit bien.
- Une **banane abîmée** → forte erreur : sa distribution est hors du domaine appris.

Un **seuil optimal** est déterminé via le critère de Youden (maximisation de TPR − FPR) sur la courbe ROC, sur les données de validation uniquement.

<p align="center">
  <img src="outputs_freshness/vae_reconstruction_errors.png" width="75%" alt="Erreurs de reconstruction VAE">
</p>

*Distribution des erreurs MSE sur le test set. Les deux classes se séparent raisonnablement bien, même si un chevauchement subsiste. La ligne pointillée indique le seuil optimal.*

#### Résultats

| Métrique | Valeur |
|---|---|
| Accuracy | 86,94 % |
| Precision | 84,52 % |
| Recall | 90,45 % |
| F1-score | 87,38 % |
| AUC-ROC | 0,8859 |

*Performances du VAE comme détecteur d'anomalies sur le test set.*

Le modèle atteint **90,45 % de Recall**, ce qui signifie qu'il détecte 9 bananes abîmées sur 10 sans jamais en avoir vu une seule à l'entraînement. Les erreurs restantes s'expliquent par des cas limites : bananes fraîches à la couleur atypique, ou bananes abîmées dont la dégradation est encore peu visible.

### Synthèse de la Partie II

| Modèle | Accuracy | Recall | AUC | Supervision |
|---|---|---|---|---|
| Random Forest (HSV+HOG+LBP) | **98,73 %** | **100,00 %** | **0,9997** | Supervisé |
| VAE (détecteur d'anomalies) | 86,94 % | 90,45 % | 0,8859 | Non supervisé |

*Comparaison des deux approches de détection de maturité.*

<p align="center">
  <img src="outputs_freshness/roc_curves.png" width="70%" alt="Courbes ROC comparatives">
</p>

*Courbes ROC comparatives. Le Random Forest (AUC ≈ 1,0) est quasi-parfait ; le VAE (AUC ≈ 0,89) reste très performant pour un modèle n'ayant jamais vu d'image abîmée.*

Les deux approches ne sont **pas en compétition directe** — elles répondent à des contraintes opérationnelles différentes. Le **Random Forest** est le choix évident lorsqu'on dispose d'images étiquetées des deux classes : précis, rapide, interprétable. Le **VAE** est pertinent lorsque les images de la classe négative sont rares ou difficiles à étiqueter. La baisse de performance du VAE (≈12 points) est le prix de l'absence de supervision, un compromis souvent acceptable en conditions réelles.

---

## Bilan général et discussion

### Récapitulatif des résultats

**Partie I — Classification de fruits**

| Modèle | Test Accuracy | Remarque |
|---|---|---|
| Random Forest | 96,89 % | Solide baseline, pixels bruts 32×32 |
| CNN Simple | 94,11 % | Légèrement sous-performant (peu de données) |
| ResNet18 | **99,89 %** | Quasi-parfait grâce au transfer learning |

**Partie II — Détection de maturité**

| Modèle | Test Accuracy | AUC |
|---|---|---|
| Random Forest (features) | **98,73 %** | 0,9997 |
| VAE (anomalie) | 86,94 % | 0,8859 |

### Points saillants

**Le transfer learning change la donne.** Le ResNet18 obtient 99,89 % là où notre CNN from scratch plafonne à 94 %. Sur un dataset de 4 200 images, disposer de features pré-apprises sur 1,2 million d'images fait une différence considérable.

**La couleur est un signal très puissant pour les fruits.** Dans les deux parties, les modèles basés sur la couleur dominent. La Grad-CAM le confirme visuellement : le réseau regarde bien les zones colorées caractéristiques de chaque fruit.

**La construction du dataset est aussi importante que le modèle.** Le travail de scraping et de curation manuelle a représenté une part non négligeable de l'effort total.

**Le VAE apporte une vraie valeur ajoutée conceptuelle.** Même avec des performances inférieures au Random Forest, le VAE illustre un paradigme radicalement différent : il apprend ce qu'est une banane fraîche plutôt que d'apprendre la frontière entre fraîche et abîmée.

### Difficultés rencontrées

**Fuite de données (data leakage) dans le VAE.** Une première version du code entraînait le VAE sur la totalité des images fraîches disponibles, y compris celles du val/test. Ce biais a été corrigé.

**Compatibilité Windows.** Plusieurs incompatibilités ont été rencontrées : `num_workers > 0` dans les DataLoaders provoque des crashes multiprocessing sur Windows ; les caractères Unicode dans les prints causaient des erreurs d'encodage (cp1252) ; certaines API PyTorch ont changé de signature en v2.x.

**Qualité du scraping.** Les images téléchargées via Bing contenaient des éléments non pertinents (illustrations, dessins). Une vérification manuelle systématique a été nécessaire.

---

## Conclusion

Ce projet a permis de construire une pipeline complète de vision par ordinateur sur des images de fruits, en comparant rigoureusement plusieurs approches de complexité croissante.

En classification multi-classes (Partie I), le **ResNet18 fine-tuné** s'est imposé comme la meilleure approche avec 99,89 % d'accuracy, illustrant l'efficacité du transfer learning sur des datasets de taille modérée. La Grad-CAM a permis de valider que le réseau utilise bien des critères visuels pertinents.

En détection de maturité (Partie II), le **Random Forest avec features HSV/HOG/LBP** atteint des performances quasi-parfaites (98,73 %, Recall = 100 %), confirmant que la couleur est le signal dominant. Le **VAE comme détecteur d'anomalies** apporte une contribution originale : avec 86,94 % d'accuracy sans jamais avoir vu d'image abîmée à l'entraînement, il démontre le potentiel de l'apprentissage non supervisé pour des problèmes de contrôle qualité industriel.

Ce projet illustre un principe fondamental : le meilleur modèle dépend autant des contraintes opérationnelles (données disponibles, interprétabilité, coût d'annotation) que des performances brutes.

---

## Bibliographie

1. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
2. Kingma, D.P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*. ICLR 2014.
3. Selvaraju, R.R., Cogswell, M., Das, A., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017.
4. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.

---

## Annexes

### Hyperparamètres

| Paramètre | P.I CNN | P.I ResNet | P.II RF | P.II VAE |
|---|---|---|---|---|
| Image size | 224×224 | 224×224 | 224×224 | 64×64 |
| Batch size | 32 | 32 | — | 32 |
| Optimiseur | Adam | Adam | — | Adam |
| Learning rate | 10⁻³ | 10⁻³ / 10⁻⁴ | — | 10⁻³ |
| Epochs max | 20 | 5 + 15 | — | 50 |
| Early stopping | patience=5 | patience=5 | — | — |
| Régularisation | Dropout(0,5) | — | — | β=1 |
| Latent dim | — | — | — | 128 |

### Environnement technique

- Python 3.11, PyTorch 2.x, torchvision
- scikit-learn, scikit-image, OpenCV (cv2)
- Entraînement sur CPU (Windows 11)
- Librairies de visualisation : matplotlib, seaborn

### Grad-CAM : note technique

Grad-CAM est implémenté via les hooks PyTorch (`register_forward_hook` et `register_full_backward_hook`) sur `layer4` de ResNet18. La couche cible produit des feature maps de taille 7×7×512, interpolées bilinéairement à 224×224 pour la visualisation. La ReLU finale ne conserve que les activations qui contribuent positivement au score de la classe cible, éliminant les régions qui inhibent la décision.

Grad-CAM est exécuté en mode `model.eval()` avec gradients activés uniquement pour la passe backward, sur CPU.
