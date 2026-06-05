# Outil d'Évaluation du Risque de Crédit et d'Audit de Décision

Projet réalisé dans le cadre d'un parcours autodidacte en Machine Learning appliqué à la Finance. L'objectif est de reproduire les outils de scoring utilisés en banque de détail, en intégrant dès la conception les contraintes d'explicabilité réglementaire (RGPD, Bâle III).

**Dataset :** Give Me Some Credit — Kaggle (150 000 clients, compétition 2011)
**Performance :** AUC-ROC 0.849 — Recall défaut 70%
**Auteur :** Bilel Bencherif — Developpement de compétences autodidacte

## Fonctionnalités

- **Pipeline d'inférence synchrone** avec collecte des variables financières et ordonnancement strict des features selon le schéma mémorisé lors de la phase d'entraînement.
- **Auditabilité réglementaire** via génération automatique d'un diagramme de contribution locale (Waterfall Plot) issu d'un explainer SHAP sérialisé — chaque décision de refus est justifiable variable par variable.
- **Analyse automatisée des facteurs de risque** : les contributions SHAP supérieures au seuil critique sont isolées pour identifier les variables prépondérantes du profil de risque.

## Architecture

```
scoring-credit/
├── app.py                      # Interface Streamlit et moteur d'inférence
├── model_scoring_credit.pkl    # Modèle XGBoost sérialisé
├── shap_explainer_credit.pkl   # Explainer SHAP sérialisé
├── feature_columns.json        # Ordre exact des features d'entraînement
├── requirements.txt            # Dépendances Python
└── README.md
```

## Variables d'entrée

| Feature | Type | Description |
|---|---|---|
| RevolvingUtilizationOfUnsecuredLines | Float | Ratio du solde sur lignes de crédit renouvelables |
| age | Int | Âge du demandeur |
| NumberOfTime30-59DaysPastDueNotWorse | Int | Retards de paiement 30-59 jours |
| DebtRatio | Float | Charges mensuelles / revenu brut |
| MonthlyIncome | Float | Revenu mensuel brut |
| NumberOfOpenCreditLinesAndLoans | Int | Nombre de lignes de crédit actives |
| NumberOfTimes90DaysLate | Int | Retards graves supérieurs à 90 jours |
| NumberRealEstateLoansOrLines | Int | Nombre de prêts immobiliers |
| NumberOfTime60-89DaysPastDueNotWorse | Int | Retards de paiement 60-89 jours |
| NumberOfDependents | Int | Personnes à charge |

## Installation et lancement

```
git clone https://github.com/bb-anderson/scoring-credit.git
cd scoring-credit
pip install streamlit pandas numpy xgboost shap matplotlib joblib
streamlit run app.py
```

## Méthodologie

- Données nettoyées par imputation médiane sur les valeurs manquantes (MonthlyIncome, NumberOfDependents).
- Déséquilibre de classes corrigé via scale_pos_weight=14 — le dataset contient 93.3% de bons payeurs et 6.7% de défauts.
- Comparaison RandomForest (AUC 0.836, recall défaut 20%) vs XGBoost (AUC 0.849, recall défaut 70%).
- L'explainer SHAP est sérialisé depuis la phase d'entraînement pour garantir la stabilité de la expected_value en production.

---

Colle ça dans ton README.md sur GitHub, puis push. On déploie ensuite ?
