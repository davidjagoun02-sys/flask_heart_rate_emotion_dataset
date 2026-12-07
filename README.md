# Flask Heart Rate Emotion Dataset

Application Flask d’inférence pour les pipelines scikit-learn de classification d’émotions. L’interface permet de choisir le modèle 3 classes ou binaire, affiche la prédiction et ses probabilités, et conserve les 20 dernières prédictions dans le navigateur.

## Fichiers des modèles

Placez les deux pipelines entraînés dans `models/` :

- `models/emotion_pipeline.pkl` : classes `calme`, `actif_neg`, `actif_pos`
- `models/emotion_pipeline_binaire.pkl` : classes `calme`, `actif`

Les pipelines doivent être des objets scikit-learn chargés avec joblib/pickle et exposer `predict`, `predict_proba` et `classes_`. Ne chargez que des fichiers `.pkl` provenant d’une source de confiance.

Les deux pipelines sont inclus dans `models/`. Ils ont été reconstruits à partir du CSV `EMOTIONAL/heart_rate_emotion_dataset.csv`, avec les mappings et paramètres de production de [heart_rate_emotion_dataset.ipynb](https://colab.research.google.com/drive/1vbWhGVGFEV02jNR8ZUdxvQ-8qpPhUlUt#scrollTo=qrASjo0qyzOP). Le CSV d’entraînement n’est pas nécessaire à l’inférence ni au déploiement.

Flask ne lance pas le notebook et ne se connecte pas à une session Colab active : il charge les deux fichiers `.pkl` produits par ses cellules de production. Si le notebook change, réexécutez ses cellules d’entraînement, téléchargez les deux fichiers avec `from google.colab import files; files.download("emotion_pipeline.pkl"); files.download("emotion_pipeline_binaire.pkl")`, remplacez les fichiers dans `models/`, puis redéployez l’application.

## Démarrage local (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Ouvrir <http://127.0.0.1:5000/>.

## API

- `GET /` : interface web.
- `POST /predict` : prédit l’émotion et renvoie la probabilité par classe.
- `GET /health` : vérifie que les deux modèles ont été chargés.

Exemple :

```json
{
  "heart_rate": 78,
  "model": "three_class"
}
```

Pour le modèle binaire, utilisez `"model": "binary"`. La fréquence doit être un entier de 30 à 220 bpm. Réponse : `heart_rate`, `model`, `model_name`, `prediction`, `prediction_label` et `probabilities`.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Déploiement sur Render

Le Blueprint `render.yaml` configure un service web Python avec Gunicorn et `/health` comme contrôle de disponibilité. Publiez le code sur GitHub en incluant les deux fichiers de modèle dans `models/`, puis choisissez **New > Blueprint** et reliez le dépôt.

- Si le dépôt contient uniquement le contenu de `flask_heart_rate_emotion_dataset`, utilisez le `render.yaml` de ce dossier.
- Si le dépôt correspond au dossier parent `Malaria`, utilisez `../render.yaml` : il définit `flask_heart_rate_emotion_dataset` comme `rootDir`.

Le plan gratuit de Render peut mettre le service en veille après une période d’inactivité. L’historique est stocké uniquement dans le navigateur utilisé et n’est pas partagé entre appareils.
