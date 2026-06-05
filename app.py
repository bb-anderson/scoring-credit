import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt
import joblib

# ==========================================
# 1. GESTION DU CHEMIN ET CHARGEMENT DES ARTEFACTS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_scoring_credit.pkl")
EXPLAINER_PATH = os.path.join(BASE_DIR, "shap_explainer_credit.pkl")

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Fichier modèle introuvable à l'emplacement : {MODEL_PATH}")
        st.stop()
    if not os.path.exists(EXPLAINER_PATH):
        st.error(f"Fichier explainer SHAP introuvable à l'emplacement : {EXPLAINER_PATH}")
        st.stop()
        
    # Chargement du modèle XGBoost et de l'explainer figé en R&D
    model = joblib.load(MODEL_PATH)
    explainer = joblib.load(EXPLAINER_PATH)
    return model, explainer

model, explainer = load_artifacts()

# Ordre exact des colonnes requis par le modèle XGBoost
EXACT_FEATURES_ORDER = [
    'RevolvingUtilizationOfUnsecuredLines',
    'age',
    'NumberOfTime30-59DaysPastDueNotWorse',
    'DebtRatio',
    'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans',
    'NumberOfTimes90DaysLate',
    'NumberRealEstateLoansOrLines',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfDependents'
]

# Initialisation des variables de session pour mémoriser les calculs
if 'prediction_proba' not in st.session_state:
    st.session_state.prediction_proba = None
if 'calcul_effectue' not in st.session_state:
    st.session_state.calcul_effectue = False

# ==========================================
# 2. INTERFACE UTILISATEUR (DESIGN BANCAIRE)
# ==========================================

st.title("Système d'Octroi de Crédit — Risque & Conformité")
st.caption("Application d'évaluation du risque de défaut de paiement à l'horizon 2 ans — Version Audit")
st.markdown("---")

tab_simulation, tab_explicabilite = st.tabs([
    "Évaluation du Dossier", 
    "Analyse de Justification (SHAP)"
])

with tab_simulation:
    st.subheader("1. Informations Financières et Profil")
    
    col_perso, col_finance = st.columns(2)
    
    with col_perso:
        age = st.number_input("Âge du demandeur", min_value=18, max_value=100, value=45)
        dependents = st.selectbox("Nombre de personnes à charge", [0, 1, 2, 3, "4+"])
        nb_dependents = 4 if dependents == "4+" else int(dependents)
        monthly_income = st.number_input("Revenu mensuel brut (€)", min_value=0, value=5000)
        revolving_util = st.slider("Taux d'utilisation des lignes de crédit revolving", 0.0, 2.0, 0.3, step=0.05)

    with col_finance:
        open_loans = st.slider("Nombre de crédits en cours (conso, cartes)", 0, 30, 5)
        real_estate_loans = st.slider("Nombre de prêts immobiliers actifs", 0, 10, 1)
        mensualites_totales = st.number_input("Total des charges fixes mensuelles (Crédits, Loyers, Pensions) (€)", min_value=0, value=1500)
        
        # Calcul et bridage du ratio
        if monthly_income > 0:
            raw_debt_ratio = mensualites_totales / monthly_income
        else:
            raw_debt_ratio = 5.0
        debt_ratio = min(max(raw_debt_ratio, 0.0), 5.0)
        
        # Affichage sous forme de Métrique Bancaire rigoureuse
        st.metric(
            label="Taux d'Engagements Fixes Calculé", 
            value=f"{debt_ratio * 100:.1f} %", 
            delta=f"Marge / plafond : {(5.0 - debt_ratio):.2f}" if debt_ratio < 5.0 else "Plafonné au maximum",
            delta_color="normal" if debt_ratio <= 0.35 else "inverse"
        )

    st.markdown("---")
    st.subheader("2. Historique des Incidents de Paiement (24 derniers mois)")
    col_30, col_60, col_90 = st.columns(3)
    
    with col_30:
        past_due_30_59 = st.slider("Retards de 30 à 59 jours (nb de fois)", 0, 10, 0)
    with col_60:
        past_due_60_89 = st.slider("Retards de 60 à 89 jours (nb de fois)", 0, 10, 0)
    with col_90:
        past_due_90plus = st.slider("Retards de 90 jours et plus (nb de fois)", 0, 10, 0)

    # ==========================================
    # 3. CONFORMITÉ & PREPARATION DATA
    # ==========================================

    features_dict = {
        'RevolvingUtilizationOfUnsecuredLines': revolving_util,
        'age': age,
        'NumberOfTime30-59DaysPastDueNotWorse': past_due_30_59,
        'DebtRatio': debt_ratio,
        'MonthlyIncome': monthly_income,
        'NumberOfOpenCreditLinesAndLoans': open_loans,
        'NumberOfTimes90DaysLate': past_due_90plus,
        'NumberRealEstateLoansOrLines': real_estate_loans,
        'NumberOfTime60-89DaysPastDueNotWorse': past_due_60_89,
        'NumberOfDependents': nb_dependents
    }

    input_df = pd.DataFrame([features_dict])[EXACT_FEATURES_ORDER]

    st.markdown("---")
    st.write("### Données techniques transmises au modèle :")
    st.dataframe(input_df)

    # Déclenchement du calcul
    if st.button("Exécuter l'algorithme d'évaluation du risque", use_container_width=True):
        st.session_state.prediction_proba = model.predict_proba(input_df)[0][1]
        st.session_state.calcul_effectue = True

    # Affichage persistant de la décision
    if st.session_state.calcul_effectue:
        st.subheader("3. Décision du Comité des Risques")
        col_res1, col_res2 = st.columns(2)
        seuil = 0.5
        
        with col_res1:
            st.metric(label="Score de Scorecard (Probabilité de défaut)", value=f"{st.session_state.prediction_proba * 100:.2f} %")
        with col_res2:
            if st.session_state.prediction_proba > seuil:
                st.error(f"Statut : DOSSIER REFUSÉ (Indice de risque supérieur au seuil de {seuil*100:.0f}%)")
            else:
                st.success("Statut : DOSSIER APPROUVÉ (Conforme aux critères d'octroi)")

# ==========================================
# 4. CALCUL ET INTERACTIVITÉ SHAP (PERSISTANT)
# ==========================================

shap_values = explainer(input_df)

# Traduction technique -> Libellés bancaires professionnels pour le graphique et le texte
traduction_labels_graphique = {
    'NumberOfTime30-59DaysPastDueNotWorse': "Incidents de paiement récents (30-59 j)",
    'NumberOfTime60-89DaysPastDueNotWorse': "Incidents de paiement intermédiaires (60-89 j)",
    'NumberOfTimes90DaysLate': "Défauts de paiement graves (90 j et +)",
    'RevolvingUtilizationOfUnsecuredLines': "Utilisation des lignes revolving",
    'DebtRatio': "Taux d'Engagements Fixes",
    'MonthlyIncome': "Niveau de revenus mensuels",
    'age': "Âge du demandeur",
    'NumberOfOpenCreditLinesAndLoans': "Volume de crédits conso actifs",
    'NumberRealEstateLoansOrLines': "Prêts immobiliers en cours",
    'NumberOfDependents': "Personnes à charge"
}

with tab_explicabilite:
    st.subheader("Justification réglementaire de la décision (Loi IA / RGPD)")
    st.caption("Ce graphique dynamique détaille en temps réel l'impact de chaque caractéristique sur le score du client.")
    
    # Substitution des noms de colonnes techniques par des étiquettes bancaires propres sur le graphique
    noms_propres = [traduction_labels_graphique.get(name, name) for name in shap_values.feature_names]
    shap_values.feature_names = noms_propres

    # Affichage du graphique SHAP
    fig, ax = plt.subplots(figsize=(10, 4))
    shap.plots.waterfall(shap_values[0], max_display=7, show=False)
    plt.title("Facteurs d'influence (Écart à la moyenne du portefeuille)", fontsize=10, loc='left')
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("Note de Synthèse d'Audit Crédit")
    
    # Analyse des contributions SHAP
    valeurs_shap = shap_values.values[0]
    impacts = dict(zip(noms_propres, valeurs_shap))
    
    # Extraction des facteurs d'influence triés (seuil à 0.01)
    facteurs_degradants = sorted([k for k, v in impacts.items() if v > 0.01], key=lambda x: impacts[x], reverse=True)
    facteurs_attenuants = sorted([k for k, v in impacts.items() if v < -0.01], key=lambda x: impacts[x])
    
    # Rédaction sobre style "Rapport d'audit interne"
    if facteurs_degradants:
        st.markdown("### Éléments de dégradation du profil de risque")
        st.markdown("L'augmentation constatée de l'indice de risque de défaut est principalement corrélée aux variables suivantes :")
        for f in facteurs_degradants[:3]:
            st.markdown(f"* **{f}** (impact haussier direct sur la probabilité de sinistre).")
    
    if facteurs_attenuants:
        st.markdown("### Éléments de réassurance et facteurs atténuants")
        st.markdown("La solidité du dossier et la pondération du score reposent sur les critères structurels suivants :")
        for f in facteurs_attenuants[:3]:
            st.markdown(f"* **{f}** (facteur de réduction du risque validé par le modèle).")
        
    if not facteurs_degradants and not facteurs_attenuants:
        st.markdown("### Conclusion d'audit")
        st.markdown("L'analyse statistique montre que les caractéristiques de ce tiers sont en parfaite adéquation avec le profil type moyen du portefeuille. Aucun écart significatif ou anomalie de comportement n'est détecté.")
        