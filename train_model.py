import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import joblib
import shap
import json

# Dataset : Give Me Some Credit (Kaggle) — cs-training.csv non versionné (150 000 lignes)
# https://www.kaggle.com/c/GiveMeSomeCredit

# ── 1. CHARGEMENT ET NETTOYAGE ───────────────────────────────────
df = pd.read_csv('cs-training.csv')
df = df.drop(columns=['Unnamed: 0'])

# ⚠️ Limite connue : la médiane est calculée sur tout le dataset AVANT le split
# → légère fuite train/test (voir README, section limites)
df['MonthlyIncome'].fillna(df['MonthlyIncome'].median(), inplace=True)
df['NumberOfDependents'].fillna(df['NumberOfDependents'].median(), inplace=True)

# ── 2. SPLIT ─────────────────────────────────────────────────────
X = df.drop(columns=['SeriousDlqin2yrs'])
y = df['SeriousDlqin2yrs']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train:", X_train.shape)
print("Test:", X_test.shape)

# ── 3. BASELINE — RANDOMFOREST ───────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n=== RandomForest (baseline) ===")
print(classification_report(y_test, y_pred))
print("AUC-ROC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

# ── 3B. ESSAI INTERMÉDIAIRE — RANDOMFOREST REPONDÉRÉ ────────────
# Avec class_weight balanced pour corriger le déséquilibre
model_balanced = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1,
                                        class_weight='balanced')
model_balanced.fit(X_train, y_train)
y_pred_balanced = model_balanced.predict(X_test)

print("\n=== RandomForest class_weight='balanced' ===")
print(classification_report(y_test, y_pred_balanced))
print("AUC-ROC:", roc_auc_score(y_test, model_balanced.predict_proba(X_test)[:, 1]))

# ── 4. MODÈLE FINAL — XGBOOST ────────────────────────────────────
# scale_pos_weight compense le déséquilibre : 139974 / 10026 ≈ 14
model_xgb = XGBClassifier(
    n_estimators=100,
    scale_pos_weight=14,
    random_state=42,
    eval_metric='auc',
    verbosity=0
)
model_xgb.fit(X_train, y_train)
y_pred_xgb = model_xgb.predict(X_test)

print("\n=== XGBoost scale_pos_weight=14 ===")
print(classification_report(y_test, y_pred_xgb))
print("AUC-ROC:", roc_auc_score(y_test, model_xgb.predict_proba(X_test)[:, 1]))

# ── 5. COURBE ROC ────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, model_xgb.predict_proba(X_test)[:, 1])

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue',
         label=f"XGBoost (AUC = {roc_auc_score(y_test, model_xgb.predict_proba(X_test)[:, 1]):.3f})")
plt.plot([0, 1], [0, 1], color='grey', linestyle='--', label='Modèle aléatoire')
plt.xlabel('Taux de faux positifs')
plt.ylabel('Taux de vrais positifs')
plt.title('Courbe ROC — Scoring de Crédit')
plt.legend()
plt.grid(True)
plt.savefig('roc_curve.png')
plt.show()

# ── 6. ARTEFACTS POUR L'APPLICATION ──────────────────────────────
# Sauvegarde du modèle prédictif champion
joblib.dump(model_xgb, 'model_scoring_credit.pkl')

# Sauvegarde de l'explainer SHAP pour figer la base de référence (expected_value)
explainer = shap.TreeExplainer(model_xgb)
joblib.dump(explainer, 'shap_explainer_credit.pkl')

# Sauvegarder l'ordre exact des colonnes
columns = X_train.columns.tolist()
with open('feature_columns.json', 'w') as f:
    json.dump(columns, f)

print("\nTout sauvegarde :")
print("- model_scoring_credit.pkl")
print("- shap_explainer_credit.pkl")
print("- feature_columns.json")
print("- roc_curve.png")
