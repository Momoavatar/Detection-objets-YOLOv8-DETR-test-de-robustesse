# 🐠 Détection d'espèces de poissons avec YOLOv8 et DETR

Projet de vision par ordinateur comparant deux familles de détecteurs d'objets, **YOLOv8** (CNN, une seule passe) et **DETR** (Transformer, sans ancres), sur un jeu de données de poissons de récif. Le projet inclut aussi une **étude de robustesse de YOLOv8 face aux attaques adversariales** (FGSM, PGD, DeepFool).

---

## 📑 Sommaire

- [Contexte](#-contexte)
- [Dataset](#-dataset)
- [Structure du dépôt](#-structure-du-dépôt)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Partie 1 : YOLOv8](#-partie-1--yolov8)
- [Partie 2 : DETR](#-partie-2--detr)
- [Partie 3 : Robustesse aux attaques adversariales](#-partie-3--robustesse-de-yolov8-aux-attaques-adversariales)
- [Conclusion](#-conclusion)
- [Pistes d'amélioration](#-pistes-damélioration)
- [Auteur](#-auteur)

---

## 🎯 Contexte

La détection d'objets consiste à **localiser** et **classifier** les objets présents dans une image.

| Modèle | Principe |
|--------|----------|
| **YOLO** (You Only Look Once) | Prédit directement boîtes englobantes et classes en une seule passe : rapide et efficace. |
| **DETR** (DEtection TRansformer) | Utilise des Transformers et un mécanisme d'attention globale, sans ancres. |

Malgré leurs performances, ces modèles restent vulnérables aux **attaques adversariales** : de légères perturbations, imperceptibles à l'œil, peuvent fausser leurs prédictions. Ce projet évalue cette robustesse avec trois méthodes classiques : **FGSM**, **PGD** et **DeepFool**.

## 🗂️ Dataset

Dataset **Fish Species Mega** (Roboflow Universe) : [lien](https://universe.roboflow.com/sonalyst/fish-species-mega/dataset/1)

- **2158 images**, 4 classes : `Yellow-Tang`, `Three-Striped-Damselfish`, `Orange-Clown`, `Blue-Tang`

| Ensemble | Images |
|----------|--------|
| Train | 1682 |
| Validation | 261 |
| Test | 215 |

Le dataset est téléchargé au format **YOLOv8** pour YOLO et au format **COCO** pour DETR.

## 📁 Structure du dépôt

```
Détection-objets-YOLOv8-DETR-test-de-robustesse
├── assets/                                                  # Figures utilisées dans le README
    ├── confusion_matrix.png
    ├── detr_coco_eval.png
    ├── pr_curve.png
├── runs_backup2final                                        # resultats train/predict/val du modele yolo
    ├── predict/
    ├── train/
    ├── val/
├── Fish_species_yolo_detr(1).ipynb                          # Notebook complet (YOLOv8, DETR, attaques)
├── Detection_d_objets_avec_les_modeles_YOLO_et_DETR.pptx    # Présentation du projet
└── README.md
```

## ⚙️ Installation

Le notebook est conçu pour **Google Colab avec GPU** (Runtime → Modifier le type d'exécution → GPU).

Principales dépendances :

```bash
pip install ultralytics roboflow
pip install transformers pytorch-lightning timm coco_eval
pip install supervision==0.3.0 --index-url https://test.pypi.org/simple/
pip install matplotlib numpy pillow torch torchvision
```

### 🔑 Clé API Roboflow

Le téléchargement du dataset nécessite une clé API Roboflow.

```python
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["votre cle secret"])
project = rf.workspace("sonalyst").project("fish-species-mega")
dataset = project.version(1).download("yolov8")   # ou "coco" pour DETR
```

## ▶️ Utilisation

1. Ouvrir `Fish_species_yolo_detr.ipynb` dans Google Colab.
2. Renseigner votre clé API Roboflow (voir ci-dessus).
3. Exécuter les cellules dans l'ordre : YOLOv8 → DETR → attaques adversariales.

---

## 🚀 Partie 1 : YOLOv8

### Pipeline

1. Installation des dépendances (`roboflow`, `ultralytics`)
2. Téléchargement du dataset avec Roboflow, puis mise à jour des chemins `train`, `valid` et `test` dans `data.yaml`
3. Vérification de l'installation d'Ultralytics
4. Entraînement du modèle
5. Évaluation sur l'ensemble de validation
6. Prédictions sur l'ensemble de test (sauvegardées dans `runs/detect/predict`)

### Configuration d'entraînement

```bash
yolo train model=yolov8n.pt data=Fish-Species-Mega-1/data.yaml epochs=160 imgsz=320
yolo val   model=runs/detect/train/weights/best.pt data=Fish-Species-Mega-1/data.yaml imgsz=320
yolo detect predict model=runs/detect/train/weights/best.pt source=Fish-Species-Mega-1/test/images imgsz=320
```

| Paramètre | Valeur |
|-----------|--------|
| Modèle | YOLOv8n (pré-entraîné) |
| Epochs | 160 |
| Taille d'image | 320 |

### Résultats sur l'ensemble de validation (261 images)

| Classe | Images | Instances | Précision | Rappel | mAP50 | mAP50-95 |
|--------|:------:|:---------:|:---------:|:------:|:-----:|:--------:|
| **Toutes** | 261 | 349 | 0.924 | 0.900 | 0.954 | 0.742 |
| Blue-Tang | 50 | 59 | 0.955 | 0.966 | 0.976 | 0.793 |
| Orange-Clown | 60 | 83 | 0.945 | 0.826 | 0.901 | 0.676 |
| Three-Striped-Damselfish | 94 | 127 | 0.894 | 0.898 | 0.970 | 0.799 |
| Yellow-Tang | 45 | 80 | 0.904 | 0.912 | 0.968 | 0.701 |

**Lecture globale** : 92,4 % des détections sont correctes (peu de faux positifs) et 90,0 % des objets réellement présents sont détectés (peu de faux négatifs).

**Classement des classes** :
1. **Blue-Tang** : la plus performante (précision, rappel et mAP50 très élevés).
2. **Three-Striped-Damselfish** : excellent mAP50 (97,0 %) et bon mAP50-95 (79,9 %).
3. **Yellow-Tang** : performances équilibrées, mais localisation moins précise aux seuils IoU stricts.
4. **Orange-Clown** : la plus difficile, avec un rappel plus faible (82,6 %) et le mAP50-95 le plus bas (67,6 %). Causes possibles : objets partiellement cachés ou ressemblance avec d'autres classes.

### Matrice de confusion et courbe Précision/Rappel

<p align="center">
  <img src="assets/confusion_matrix.png" width="48%" alt="Matrice de confusion YOLOv8"/>
  <img src="assets/pr_curve.png" width="48%" alt="Courbe Précision/Rappel YOLOv8"/>
</p>

---

## 🤖 Partie 2 : DETR

### Pipeline

1. Configuration de l'environnement
2. Chargement du dataset au format **COCO**, visualisation d'une image annotée, création des `DataLoader`
3. Création du modèle DETR avec **PyTorch Lightning** et entraînement
4. Inférence et visualisation sur l'ensemble de test
5. Évaluation **COCO** sur l'ensemble de test
6. Sauvegarde et rechargement du modèle entraîné

### Configuration d'entraînement

| Paramètre | Valeur |
|-----------|--------|
| Checkpoint de départ | `facebook/detr-resnet-50` |
| Epochs | 15 |
| Learning rate | 1e-4 |
| Learning rate (backbone) | 1e-5 |
| Weight decay | 1e-4 |
| Batch size | 4 (accumulation de gradient : 8) |
| Gradient clipping | 0.1 |
| Seuil de confiance (inférence) | 0.5 |

### Résultats : évaluation COCO sur l'ensemble de test

| Métrique | Valeur |
|----------|:------:|
| AP @ IoU=0.50:0.95 (toutes tailles) | **0.570** |
| AP @ IoU=0.50 | 0.797 |
| AP @ IoU=0.75 | 0.621 |
| AP (objets moyens) | 0.468 |
| AP (grands objets) | 0.608 |
| AR (maxDets=1) | 0.604 |
| AR (maxDets=10) | 0.697 |
| AR (maxDets=100) | 0.704 |
| AR (objets moyens) | 0.571 |
| AR (grands objets) | 0.730 |

**Lecture** :
- Une AP globale de 57,0 % est une bonne performance moyenne.
- La précision à IoU = 0.50 est élevée (79,7 %) : le modèle détecte de façon fiable, même avec une localisation approximative.
- Le modèle détecte mieux les **grands objets** que les objets moyens, ce qui est attendu.
- Les valeurs `-1.000` pour les petits objets signifient qu'il n'y a **aucune annotation de petite taille** dans le jeu de test : la métrique n'est pas évaluable.

<p align="center">
  <img src="assets/detr_coco_eval.png" width="70%" alt="Évaluation COCO de DETR"/>
</p>

---

## 🛡️ Partie 3 : Robustesse de YOLOv8 aux attaques adversariales

Trois types d'attaques adversariales sont appliquées au modèle YOLOv8 entraîné. La fonction de perte utilisée est l'opposé de la confiance moyenne de détection : l'attaque cherche à la réduire.

| Attaque | Principe | Paramètres (notebook) |
|---------|----------|------------------------|
| **FGSM** (Fast Gradient Sign Method) | Un seul pas dans la direction du signe du gradient de la perte. | `epsilon=0.02` |
| **PGD** (Projected Gradient Descent) | Version itérative de FGSM, avec projection dans une boule de rayon ε après chaque pas. | `epsilon=0.02`, `alpha=0.005`, `num_iter=20` |
| **DeepFool** | Perturbations minimales itératives vers la frontière de décision. | `num_iter=10`, `overshoot=0.02` |

### Résultats observés (sur des images de test)

| Attaque | Observation |
|---------|-------------|
| **FGSM** | Légère baisse de confiance (94,4 % → 93,3 % et 89,0 %) et apparition d'une confusion (Orange-Clown à 26,6 %). |
| **PGD** | Confiance quasi inchangée (94,4 % → 94,3 %). |
| **DeepFool** | Prédiction principale conservée (Blue-Tang à 85,6 %), mais apparition d'une fausse détection secondaire (Orange-Clown à 35,1 %). |

> ⚠️ Ces résultats proviennent d'**exemples individuels** (une image par attaque), pas d'une évaluation sur tout l'ensemble de test. Ils illustrent un comportement mais ne constituent pas une mesure statistique de la robustesse.

### Défenses envisagées

- **Entraînement adversarial** : intégrer des exemples FGSM / PGD / DeepFool dans l'entraînement.
- **Réseau débruiteur** (*denoising autoencoder*) : nettoyer les images avant de les passer à YOLOv8.

---

## ✅ Conclusion

- **YOLOv8** atteint un mAP50 de **95,4 %** sur la validation avec un modèle léger (YOLOv8n, images 320×320).
- **DETR** obtient une AP COCO de **57,0 %** et une AP50 de **79,7 %** sur le test après 15 epochs.
- YOLOv8 se montre globalement robuste aux attaques testées, notamment PGD, mais reste sensible à FGSM et DeepFool, qui introduisent des confusions de classes.

> Les métriques de YOLO (validation, mAP50 / mAP50-95) et de DETR (test, AP COCO) ne sont pas calculées sur les mêmes ensembles ni avec la même convention : elles ne sont pas directement comparables.

## 🔭 Pistes d'amélioration

- Évaluer les attaques sur l'ensemble du jeu de test (taux de succès, baisse de mAP) plutôt que sur des images isolées.
- Appliquer les mêmes attaques à **DETR** et comparer la robustesse des deux architectures.
- Évaluer YOLOv8 sur l'ensemble de test avec les mêmes métriques que DETR pour une vraie comparaison.
- Mettre en œuvre l'entraînement adversarial et le débruiteur, puis mesurer le gain.
- Tester des variantes plus grandes (YOLOv8s/m) et une résolution plus élevée.

## 👤 Auteur

**Mouhamed NGOM** 
Ingénieur en Données et Intelligence Artificielle

- GitHub : [@Momoavatar](https://github.com/Momoavatar)
- Email : [ngommouhamed718@gmail.com](mailto\:ngommouhamed718@gmail.com)


<!-- Ajoutez ici vos liens : LinkedIn, e-mail, etc. -->
