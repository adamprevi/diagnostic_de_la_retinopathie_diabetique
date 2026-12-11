# DIT RETINA AI

Prototype Streamlit d'analyse expérimentale de photographies du fond d'œil avec deux modèles :
- ResNet50 (entrée 224 x 224)
- EfficientNetB3 (entrée 300 x 300)

## 1. Structure attendue

```text
DIT_Retina_AI/
├── app.py
├── requirements.txt
├── logo_dit.webp
└── models/
    ├── resnet50_dr.keras
    └── efficientnetb3_dr.keras
```

Copiez vos deux modèles entraînés dans `models/` avec les noms indiqués.

## 2. Installation locale

Python 3.10 ou 3.11 recommandé.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 3. Important : cohérence avec le notebook

Le prétraitement de `preprocess_retina()` est un exemple cohérent avec les paramètres évoqués
(GaussianBlur 3x3, CLAHE 2.0, grille 8x8, gamma 1.0). Avant toute utilisation de résultats,
vérifiez qu'il reproduit exactement la fonction et l'ordre des opérations de votre notebook.

ResNet50 reçoit `preprocess_input`. EfficientNetB3 reçoit les pixels 0–255, car la version
Keras standard intègre son propre rescaling. Vérifiez la configuration exacte de vos modèles.

Chaque modèle doit produire cinq sorties ordonnées de grade 0 à grade 4. Vérifiez que l'ordre
des classes est identique dans les deux jeux de données et dans les deux entraînements.

## 4. Sécurité et limites

- Prototype académique, non validé comme dispositif médical.
- Le score affiché est un score de sortie du modèle, pas une confiance clinique calibrée.
- Ne pas utiliser pour établir seul un diagnostic ou décider d'un traitement.
- L'historique est temporaire dans la session ; aucune base de données n'est configurée.
- N'ajoutez pas d'identifiants patients ou de données personnelles dans cette version.

## 5. Déploiement

Commencez par tester localement avec vos vrais fichiers `.keras`. Pour un déploiement en ligne,
il faudra choisir un hébergement adapté à la taille des modèles et mettre en place des mesures
de sécurité et de confidentialité des données de santé.
