import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------
# Charger le modèle et les métadonnées
# -------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("financial_inclusion_model.joblib")
    meta = joblib.load("financial_inclusion_meta.joblib")
    return model, meta

model, meta = load_model()
numeric_features = meta["numeric_features"]
categorical_features = meta["categorical_features"]
feature_order = meta["feature_order"]

st.set_page_config(page_title="Inclusion Financière en Afrique", page_icon="💳")

st.title("💳 Prédiction d'inclusion financière en Afrique")

st.markdown(
    """
Cette application prédit si un individu a un **compte bancaire** 
à partir de caractéristiques socio-démographiques.
Remplis le formulaire ci-dessous puis clique sur **Prédire**.
"""
)

# -------------------------------------------------
# Formulaire de saisie
# -------------------------------------------------
with st.form("prediction_form"):
    st.subheader("Informations sur l'individu")

    country = st.selectbox("Pays", ["Kenya", "Rwanda", "Tanzania", "Uganda"])
    year = st.selectbox("Année de l'enquête", [2016, 2017, 2018])

    location_type = st.selectbox("Type de localisation", ["Rural", "Urban"])
    cellphone_access = st.selectbox("Accès à un téléphone portable", ["Yes", "No"])

    household_size = st.number_input("Taille du ménage", min_value=1, max_value=30, value=3, step=1)
    age = st.number_input("Âge du répondant", min_value=16, max_value=100, value=30, step=1)

    gender = st.selectbox("Genre du répondant", ["Male", "Female"])
    relationship_with_head = st.selectbox(
        "Relation avec le chef de ménage",
        [
            "Head of Household",
            "Spouse",
            "Child",
            "Parent",
            "Other relative",
            "Other non-relatives"
        ]
    )

    marital_status = st.selectbox(
        "Statut marital",
        [
            "Married/Living together",
            "Single/Never Married",
            "Widowed",
            "Divorced/Seperated",
            "Dont know"
        ]
    )

    education_level = st.selectbox(
        "Niveau d'éducation",
        [
            "No formal education",
            "Primary education",
            "Secondary education",
            "Tertiary education",
            "Vocational/Specialised training",
            "Other/Dont know/RTA"
        ]
    )

    job_type = st.selectbox(
        "Type d'emploi",
        [
            "Self employed",
            "Government Dependent",
            "Formally employed Private",
            "Formally employed Government",
            "Informally employed",
            "Farming and Fishing",
            "Remittance Dependent",
            "No Income",
            "Other Income",
            "Dont Know/Refuse to answer"
        ]
    )

    submitted = st.form_submit_button("🔍 Prédire")

# -------------------------------------------------
# Construire le DataFrame pour la prédiction
# -------------------------------------------------
if submitted:
    # uniqueid n'est pas utilisé dans le modèle, on met une valeur fictive
    data_dict = {
        "country": country,
        "year": year,
        "uniqueid": "user_input",
        "location_type": location_type,
        "cellphone_access": cellphone_access,
        "household_size": household_size,
        "age_of_respondent": age,
        "gender_of_respondent": gender,
        "relationship_with_head": relationship_with_head,
        "marital_status": marital_status,
        "education_level": education_level,
        "job_type": job_type,
    }

    input_df = pd.DataFrame([data_dict])

    # S'assurer du bon ordre des colonnes
    input_df = input_df[feature_order]

    # -------------------------------------------------
    # Prédiction
    # -------------------------------------------------
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]  # probabilité d'avoir un compte

    if pred == 1:
        st.success(f"✅ Le modèle prédit que **cette personne A un compte bancaire**.\n\nProbabilité estimée : {proba:.2%}")
    else:
        st.error(f"❌ Le modèle prédit que **cette personne N'A PAS de compte bancaire**.\n\nProbabilité estimée : {proba:.2%}")