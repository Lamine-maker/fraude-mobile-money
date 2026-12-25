from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraude mobile money", page_icon="🔎")

@st.cache_resource
def charger():
    return joblib.load(Path(__file__).parent / "modele.joblib")

objet = charger()
modele, seuil = objet["pipeline"], objet["seuil"]

def variables(type_, montant, heure, solde_orig, solde_dest):
    """Mêmes transformations que dans le carnet."""
    return pd.DataFrame([{
        "type": type_,
        "log_montant": np.log1p(montant),
        "heure": heure,
        "log_solde_orig": np.log1p(solde_orig),
        "log_solde_dest": np.log1p(solde_dest),
        "ratio_montant_solde": np.clip(montant / (solde_orig + 1), 0, 10),
    }])

st.title("Détection de la fraude au mobile money")
st.write("Saisissez une transaction avant son exécution. Une forêt aléatoire estime un score de fraude.")

with st.form("saisie"):
    type_ = st.selectbox("Type de transaction", ["TRANSFER", "CASH_OUT"])
    montant = st.number_input("Montant", 0.0, 92_500_000.0, 100_000.0, step=1000.0)
    solde_orig = st.number_input("Solde de l'émetteur avant la transaction", 0.0, 60_000_000.0, 500_000.0, step=1000.0)
    solde_dest = st.number_input("Solde du destinataire avant la transaction", 0.0, 360_000_000.0, 200_000.0, step=1000.0)
    heure = st.slider("Heure (au sens de la simulation : step modulo 24)", 0, 23, 12)
    envoyer = st.form_submit_button("Analyser")

if envoyer:
    X = variables(type_, montant, heure, solde_orig, solde_dest)
    score = modele.predict_proba(X)[0, 1]
    st.metric("Probabilité estimée de fraude par le modèle", f"{score:.1%}")
    if score >= seuil:
        st.error(f"Alerte : à vérifier (score au moins égal au seuil de {seuil:.3f}).")
    else:
        st.success(f"Pas d'alerte (score inférieur au seuil de {seuil:.3f}).")
    st.write(f"Le montant représente {montant / solde_orig:.0%} du solde de l'émetteur." if solde_orig > 0
             else "Le solde de l'émetteur est nul : le modèle dispose de peu d'information.")
    st.caption("La part du solde utilisée est l'information la plus déterminante du modèle en général.")

st.subheader("Performance et limites")
st.write("Sur le jeu de test : rappel 99,7 %, précision 99,3 %.")
st.warning("Modèle appris sur des données simulées (PaySim). La probabilité n'est pas calibrée "
           "(entraînement sur un échantillon rééquilibré). Ne pas bloquer une transaction sans vérification humaine.")
