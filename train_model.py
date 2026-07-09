import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import joblib

# Dataset : Give Me Some Credit (Kaggle) — cs-training.csv non versionné (150 000 lignes)
# https://www.kaggle.com/c/GiveMeSomeCredit

# Chargement
df = pd.read_csv('cs-training.csv')
df = df.drop(columns=['Unnamed: 0'])

# Nettoyage
# ⚠️ Limite connue : la médiane est calculée sur tout le dataset AVANT le split
# → légère fuite train/test (voir README, section limites)
df['MonthlyIncome'].fillna(df['MonthlyIncome'].median(), inplace=True)
df['NumberOfDependents'].fillna(df['NumberOfDependents'].median(), inplace=True)

# Split
X = df.drop(columns=['SeriousDlqin2yrs'])
y = df['SeriousDlqin2yrs']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraînement
model_xgb = XGBClassifier(n_estimators=100, scale_pos_weight=14, random_state=42, eval_metric='auc', verbosity=0)
model_xgb.fit(X_train, y_train)

# Sauvegarde
joblib.dump(model_xgb, 'model_scoring_credit.pkl')
print("Modele sauvegarde - model_scoring_credit.pkl")

import shap
import json

# Sauvegarder l'explainer SHAP
explainer = shap.TreeExplainer(model_xgb)
joblib.dump(explainer, 'shap_explainer_credit.pkl')

# Sauvegarder l'ordre exact des colonnes
columns = X_train.columns.tolist()
with open('feature_columns.json', 'w') as f:
    json.dump(columns, f)

print("Tout sauvegarde :")
print("- model_scoring_credit.pkl")
print("- shap_explainer_credit.pkl")
print("- feature_columns.json")
