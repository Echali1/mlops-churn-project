import os, shutil, mlflow.sklearn

# Chargement direct depuis le dossier du run @production (fortunate-lamb-579)
# car le registre mlflow.db contient les chemins absolus du PC de ma collègue
RUN_MODEL_PATH = "mlruns/1/c656860a405646f495395dc26712c3a4/artifacts/model"

if os.path.exists("models/production_model"):
    shutil.rmtree("models/production_model")

model = mlflow.sklearn.load_model(RUN_MODEL_PATH)
mlflow.sklearn.save_model(model, "models/production_model")
print("Modele exporte avec succes dans models/production_model !")