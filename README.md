# Détection de posture

Petit projet Python de détection de points corporels avec MediaPipe Pose et OpenCV. Il permet d'analyser une image, de suivre une posture avec la webcam et d'évaluer des images de test.

## Prérequis

- Python 3.11 recommandé
- Une webcam pour `TestWebCam.py`

Installez les dépendances :

```bash
python -m pip install opencv-python mediapipe
```

## Utilisation

### Détecter la posture sur une image

```bash
python TestPoseDetection.py chemin/vers/image.jpg
```

Les points détectés sont affichés dans le terminal. L'image annotée est enregistrée dans `resultat_detection.jpg`.

### Enregistrer les coordonnées de la webcam

```bash
python TestWebCam.py
```

La fenêtre affiche le flux de la webcam. Appuyez sur `q` pour quitter. Les coordonnées des points détectés sont écrites dans `coordonnees_posture.csv`, à côté du script.

### Évaluer les images de test

Placez des images JPG, JPEG ou PNG dans le dossier `jeu_de_test`, puis lancez :

```bash
python evaluerjeudetest.py
```

Le nom de chaque image doit commencer par `bonne` ou `mauvaise` pour définir la posture attendue. Le script compare cette attente à sa prédiction et affiche le taux de réussite.

### Analyser le CSV

Après avoir généré `coordonnees_posture.csv` avec la webcam, lancez :

```bash
python angleClassification.py
```

Le script affiche les frames analysées et le taux de postures classées comme correctes.

## Fichiers

- `TestPoseDetection.py` : détection sur une image.
- `TestWebCam.py` : détection en direct et enregistrement des coordonnées.
- `evaluerjeudetest.py` : évaluation des images du dossier `jeu_de_test`.
- `angleClassification.py` : analyse du CSV produit par la webcam.

Les environnements virtuels, les images de test et les fichiers CSV ne sont pas inclus dans le dépôt. Ajoutez vos propres images et générez le CSV localement avant d'exécuter les scripts qui en dépendent.
