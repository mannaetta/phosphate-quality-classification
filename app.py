"""
Application Streamlit — Prédiction de la Qualité du Phosphate
================================================================
Modèle : SVM (classification A / B / C)
Auteur : Projet Phosphate — Stage d'Initiation OCP Group
================================================================
NOTE : la logique Machine Learning (modèle, scaler, prédiction,
predict_proba, noms de variables, calculs) est strictement identique
à la version d'origine. Seule l'interface graphique et des éléments
d'accompagnement (historique, export PDF, comparaisons indicatives)
ont été ajoutés.
================================================================
Dépendances supplémentaires nécessaires : reportlab
    pip install reportlab
"""

import os
import sqlite3
from contextlib import closing
import io
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

# ----------------------------------------------------------------------------
# CONFIGURATION GÉNÉRALE DE LA PAGE
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Prédiction Qualité Phosphate — OCP",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "models/svm.pkl"
SCALER_PATH = "models/scaler.pkl"
LOGO_PATH = "assets/logo_ocp.jfif"  # remplacez par le chemin réel du logo officiel OCP
METRICS_PATH = "models/metrics.json"

FEATURES = [
    "p2o5_pct", "humidite_pct", "granulometrie_mm", "silice_pct",
    "carbonate_pct", "fer_pct", "temperature_sechage", "duree_broyage_min",
]

FEATURE_LABELS = {
    "p2o5_pct": "Teneur en P₂O₅ (%)",
    "humidite_pct": "Humidité (%)",
    "granulometrie_mm": "Granulométrie (mm)",
    "silice_pct": "Silice (%)",
    "carbonate_pct": "Carbonate (%)",
    "fer_pct": "Fer (%)",
    "temperature_sechage": "Température de séchage (°C)",
    "duree_broyage_min": "Durée de broyage (min)",
}

FEATURE_ICONS = {
    "p2o5_pct": "🧪",
    "humidite_pct": "💧",
    "granulometrie_mm": "🔬",
    "silice_pct": "⚗️",
    "carbonate_pct": "🧫",
    "fer_pct": "🧲",
    "temperature_sechage": "🌡️",
    "duree_broyage_min": "⏱️",
}

# Bornes réalistes utilisées pour le formulaire (min, max, valeur par défaut, pas)
FEATURE_RANGES = {
    "p2o5_pct": (15.0, 40.0, 30.0, 0.1),
    "humidite_pct": (2.0, 20.0, 8.0, 0.1),
    "granulometrie_mm": (0.05, 2.0, 0.5, 0.01),
    "silice_pct": (0.5, 12.0, 3.5, 0.1),
    "carbonate_pct": (0.2, 8.0, 2.0, 0.1),
    "fer_pct": (0.1, 4.0, 1.0, 0.05),
    "temperature_sechage": (40, 130, 80, 1),
    "duree_broyage_min": (10, 90, 45, 1),
}

# Plages "normales" indicatives par paramètre — À REMPLACER par les
# spécifications qualité réelles du laboratoire / cahier des charges OCP.
NORMAL_RANGES = {
    "p2o5_pct": (28.0, 34.0),
    "humidite_pct": (5.0, 10.0),
    "granulometrie_mm": (0.3, 0.8),
    "silice_pct": (1.0, 5.0),
    "carbonate_pct": (1.0, 3.0),
    "fer_pct": (0.5, 1.5),
    "temperature_sechage": (60.0, 100.0),
    "duree_broyage_min": (30.0, 60.0),
}

# Moyennes indicatives du dataset — À REMPLACER par les moyennes réelles
# calculées sur le jeu de données d'entraînement (df[FEATURES].mean()).
DATASET_MEANS = {
    "p2o5_pct": 30.2,
    "humidite_pct": 7.5,
    "granulometrie_mm": 0.52,
    "silice_pct": 3.4,
    "carbonate_pct": 2.1,
    "fer_pct": 1.05,
    "temperature_sechage": 82.0,
    "duree_broyage_min": 46.0,
}

CLASS_INFO = {
    "A": {
        "titre": "Classe A — Phosphate Premium",
        "couleur": "#1B7A43",
        "couleur_fond": "#E9F5EF",
        "icone": "🟢",
        "description": (
            "Phosphate de haute qualité présentant une forte teneur en P₂O₅ "
            "et de faibles impuretés (silice, carbonate, fer)."
        ),
        "destination": "Exportation directe",
        "recommandation": "Lot éligible à l'exportation sans traitement additionnel.",
        "conclusion": (
            "Cet échantillon satisfait les critères d'un phosphate de haute "
            "qualité, éligible à l'exportation directe."
        ),
    },
    "B": {
        "titre": "Classe B — Qualité Standard",
        "couleur": "#B9770E",
        "couleur_fond": "#FBF2E4",
        "icone": "🟠",
        "description": (
            "Phosphate de qualité intermédiaire avec des impuretés modérées."
        ),
        "destination": "Industrie locale",
        "recommandation": "Lot destiné à la transformation industrielle locale (engrais, acide phosphorique).",
        "conclusion": (
            "Cet échantillon correspond à un phosphate de qualité standard, "
            "adapté à la transformation industrielle locale."
        ),
    },
    "C": {
        "titre": "Classe C — Qualité Faible",
        "couleur": "#A6392E",
        "couleur_fond": "#FBEAE8",
        "icone": "🔴",
        "description": (
            "Phosphate à faible teneur en P₂O₅ nécessitant un enrichissement "
            "avant toute utilisation industrielle."
        ),
        "destination": "Retraitement / Enrichissement",
        "recommandation": "Enrichissement recommandé (flottation, calcination) avant valorisation.",
        "conclusion": (
            "Cet échantillon présente une qualité faible et nécessite un "
            "enrichissement avant toute valorisation industrielle."
        ),
    },
}

CLASS_ORDER = ["A", "B", "C"]  # correspond à l'encodage du modèle : 0=A, 1=B, 2=C

# Métriques par défaut, utilisées uniquement si models/metrics.json est introuvable.
DEFAULT_MODEL_METRICS = {
    "modele": "SVM",
    "accuracy": 0.88,
    "f1_score": 0.875090,
    "nb_variables": len(FEATURES),
}


@st.cache_data
def charger_metriques():
    """Charge les métriques du modèle depuis models/metrics.json.

    Ce fichier est censé être (ré)écrit automatiquement à chaque entraînement
    (voir le notebook d'entraînement), afin que l'application affiche toujours
    les métriques du modèle réellement chargé, sans valeur codée en dur.
    Si le fichier est absent ou invalide, on retombe sur des valeurs par défaut.
    """
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        # on complète les clés manquantes avec les valeurs par défaut
        merged = {**DEFAULT_MODEL_METRICS, **data}
        return merged
    except (FileNotFoundError, json.JSONDecodeError):
        return DEFAULT_MODEL_METRICS


MODEL_METRICS = charger_metriques()


# ----------------------------------------------------------------------------
# STYLE — CSS PERSONNALISÉ (thème OCP : vert / blanc / gris clair / gris foncé)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --ocp-green: #0B6E4F;
        --ocp-green-dark: #094F39;
        --ocp-green-light: #E9F5EF;
        --ocp-gray-bg: #F6F7F7;
        --ocp-gray-border: #E3E6E4;
        --ocp-black: #1C2420;
        --ocp-text-soft: #55605A;
    }

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: var(--ocp-gray-bg);
    }

    /* ---------- En-tête ---------- */
    .ocp-header-wrap {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.9rem;
        margin-bottom: 0.2rem;
        animation: fadeInDown 0.6s ease;
    }
    .ocp-logo-box {
        width: 46px; height: 46px;
        background: var(--ocp-green);
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        color: white; font-weight: 800; font-size: 1.1rem;
        box-shadow: 0 4px 10px rgba(11,110,79,0.25);
    }
    .ocp-main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: var(--ocp-black);
        text-align: center;
        margin: 0;
    }
    .ocp-subtitle {
        text-align: center;
        color: var(--ocp-text-soft);
        font-size: 1.02rem;
        margin-top: 0.35rem;
        margin-bottom: 0.4rem;
        animation: fadeIn 0.8s ease;
    }
    .ocp-meta-line {
        text-align: center;
        color: var(--ocp-text-soft);
        font-size: 0.82rem;
        margin-bottom: 0.9rem;
    }
    .ocp-divider {
        height: 3px;
        border: none;
        border-radius: 3px;
        background: linear-gradient(90deg, var(--ocp-green) 0%, #BFE3D3 60%, transparent 100%);
        margin: 0.4rem 0 1.6rem 0;
    }

    /* ---------- Bannière d'accueil ---------- */
    .welcome-banner {
        background: linear-gradient(120deg, var(--ocp-green) 0%, var(--ocp-green-dark) 100%);
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        color: white;
        box-shadow: 0 6px 18px rgba(11,110,79,0.25);
        animation: fadeInUp 0.6s ease;
        margin-bottom: 1.2rem;
    }
    .welcome-banner h2 { margin: 0 0 0.5rem 0; font-weight: 800; }
    .welcome-banner p { margin: 0; line-height: 1.6; color: #EAF5EF; font-size: 0.98rem; }

    /* ---------- Cartes génériques ---------- */
    .ocp-card {
        background: white;
        border-radius: 16px;
        border: 1px solid var(--ocp-gray-border);
        box-shadow: 0 2px 10px rgba(28,36,32,0.05);
        padding: 1.3rem 1.4rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: fadeInUp 0.5s ease;
    }
    .ocp-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(28,36,32,0.10);
    }

    /* ---------- Cartes KPI (haut de page) ---------- */
    .kpi-card {
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        background: white;
        border: 1px solid var(--ocp-gray-border);
        border-left: 5px solid var(--kpi-accent, var(--ocp-green));
        box-shadow: 0 2px 10px rgba(28,36,32,0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: fadeInUp 0.5s ease;
    }
    .kpi-card:hover { transform: translateY(-3px); box-shadow: 0 10px 20px rgba(28,36,32,0.10); }
    .kpi-icon { font-size: 1.5rem; }
    .kpi-label { color: var(--ocp-text-soft); font-size: 0.85rem; font-weight: 600; margin-top: 0.3rem; }
    .kpi-value { color: var(--ocp-black); font-size: 1.55rem; font-weight: 800; margin-top: 0.1rem; }

    /* ---------- Cartes probabilités ---------- */
    .proba-card {
        border-radius: 16px;
        padding: 1rem;
        text-align: center;
        border: 1px solid var(--ocp-gray-border);
        box-shadow: 0 2px 10px rgba(28,36,32,0.05);
        transition: transform 0.2s ease;
        animation: fadeInUp 0.5s ease;
    }
    .proba-card:hover { transform: translateY(-3px); }
    .proba-card .p-icon { font-size: 1.4rem; }
    .proba-card .p-value { font-size: 1.6rem; font-weight: 800; margin: 0.15rem 0; }
    .proba-card .p-label { font-size: 0.85rem; color: var(--ocp-text-soft); }

    /* ---------- Résultat de prédiction ---------- */
    .result-card {
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        border-left: 8px solid var(--res-color);
        background: var(--res-bg);
        box-shadow: 0 4px 16px rgba(28,36,32,0.08);
        animation: fadeIn 0.5s ease;
    }
    .result-title { color: var(--res-color); font-size: 1.5rem; font-weight: 800; margin: 0; }
    .result-desc { color: var(--ocp-black); font-size: 1.0rem; margin-top: 0.6rem; line-height: 1.5; }
    .result-meta { margin-top: 0.9rem; font-size: 0.92rem; color: var(--ocp-text-soft); }
    .result-meta b { color: var(--ocp-black); }

    /* ---------- Boutons ---------- */
    .stButton>button, .stFormSubmitButton>button {
        background: var(--ocp-green) !important;
        color: white !important;
        border-radius: 10px !important;
        border: none !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.2rem !important;
        transition: background 0.2s ease, transform 0.15s ease;
    }
    .stButton>button:hover, .stFormSubmitButton>button:hover {
        background: var(--ocp-green-dark) !important;
        transform: translateY(-1px);
    }
    section[data-testid="stSidebar"] .stButton>button {
        background: white !important;
        color: var(--ocp-green-dark) !important;
        border: 1.5px solid var(--ocp-green) !important;
    }
    section[data-testid="stSidebar"] .stButton>button:hover {
        background: var(--ocp-green-light) !important;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--ocp-gray-border);
    }
    .sidebar-title { font-size: 1.15rem; font-weight: 800; color: var(--ocp-black); margin-bottom: 0.1rem; }
    .sidebar-desc { font-size: 0.85rem; color: var(--ocp-text-soft); margin-bottom: 0.8rem; }

    /* ---------- Tableau paramètres ---------- */
    .param-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 0.55rem 0.8rem; border-radius: 10px; font-size: 0.92rem;
    }
    .param-row:nth-child(odd) { background: var(--ocp-gray-bg); }
    .param-row:nth-child(even) { background: white; }
    .param-name { color: var(--ocp-black); font-weight: 600; }
    .param-value { color: var(--ocp-green-dark); font-weight: 700; }

    /* ---------- Footer ---------- */
    .ocp-footer {
        text-align: center;
        color: var(--ocp-text-soft);
        font-size: 0.85rem;
        padding: 1.4rem 0 0.6rem 0;
        line-height: 1.6;
    }
    .ocp-footer b { color: var(--ocp-black); }

    @keyframes fadeIn { from {opacity:0;} to {opacity:1;} }
    @keyframes fadeInUp { from {opacity:0; transform: translateY(10px);} to {opacity:1; transform: translateY(0);} }
    @keyframes fadeInDown { from {opacity:0; transform: translateY(-10px);} to {opacity:1; transform: translateY(0);} }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# ÉTAT DE SESSION (historique, compteur d'échantillons, valeurs des sliders)
# ----------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "historique.db")


def initialiser_db():
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL, heure TEXT NOT NULL,
            classe TEXT NOT NULL, confiance REAL NOT NULL,
            echantillon TEXT UNIQUE
        )""")


def enregistrer_prediction(classe, confiance):
    maintenant = datetime.now()
    date_str = maintenant.strftime("%d/%m/%Y")
    heure_str = maintenant.strftime("%H:%M")
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO predictions (date, heure, classe, confiance) VALUES (?, ?, ?, ?)",
            (date_str, heure_str, classe, round(confiance * 100, 1)),
        )
        echantillon_id = f"OCP-{maintenant:%Y%m%d}-{cursor.lastrowid:03d}"
        conn.execute("UPDATE predictions SET echantillon = ? WHERE id = ?",
                     (echantillon_id, cursor.lastrowid))
    return echantillon_id, date_str, heure_str


def charger_historique():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query(
            'SELECT date AS "Date", heure AS "Heure", classe AS "Classe", '
            'confiance AS "Confiance (%)", echantillon AS "Échantillon" '
            'FROM predictions ORDER BY id DESC LIMIT 10', conn
        )


initialiser_db()

SLIDER_KEYS = {f: f"val_{f}" for f in FEATURES}
for feature in FEATURES:
    key = SLIDER_KEYS[feature]
    if key not in st.session_state:
        st.session_state[key] = FEATURE_RANGES[feature][2]


def reinitialiser_parametres():
    """Remet chaque curseur à sa valeur par défaut (n'affecte pas le modèle)."""
    for feature in FEATURES:
        st.session_state[SLIDER_KEYS[feature]] = FEATURE_RANGES[feature][2]


# ----------------------------------------------------------------------------
# CHARGEMENT DU MODÈLE ET DU SCALER (mis en cache pour la performance)
# ----------------------------------------------------------------------------
@st.cache_resource
def charger_modele_et_scaler():
    modele = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return modele, scaler


try:
    modele, scaler = charger_modele_et_scaler()
except FileNotFoundError as e:
    st.error(
        "Fichiers modèle introuvables. Vérifiez que `models/svm.pkl` "
        f"et `models/scaler.pkl` existent.\n\nDétail : {e}"
    )
    st.stop()


# ----------------------------------------------------------------------------
# EN-TÊTE
# ----------------------------------------------------------------------------
if os.path.exists(LOGO_PATH):
    st.image(LOGO_PATH, width=110)
else:
    st.markdown(
        """
        <div class="ocp-header-wrap">
            <div class="ocp-logo-box">OCP</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<p class="ocp-main-title">Prédiction intelligente de la qualité du phosphate</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="ocp-subtitle">Application d\'aide à la décision basée sur le Machine Learning.</p>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<p class="ocp-meta-line">🗓️ {datetime.now().strftime("%d/%m/%Y")} &nbsp;•&nbsp; 🕒 {datetime.now().strftime("%H:%M")}</p>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="ocp-divider">', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# BANNIÈRE D'ACCUEIL
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="welcome-banner">
        <h2>👋 Bienvenue dans l'application</h2>
        <p>
        Chaque lot de minerai extrait est analysé en laboratoire afin de déterminer sa classe
        de qualité commerciale (A, B ou C). Cette classification, réalisée manuellement,
        entraîne des délais et une certaine variabilité dans les décisions. Ce projet propose
        un modèle de <b>Machine Learning (SVM)</b> capable de prédire automatiquement la qualité
        d'un lot à partir de ses caractéristiques physico-chimiques, afin d'assister les
        techniciens dans le contrôle qualité et d'accélérer la prise de décision.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# CARTES KPI (métriques chargées depuis models/metrics.json)
# ----------------------------------------------------------------------------
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

kpi_data = [
    (kpi_col1, "🧠", "Modèle utilisé", MODEL_METRICS["modele"], "#0B6E4F"),
    (kpi_col2, "🎯", "Accuracy", f"{MODEL_METRICS['accuracy']*100:.0f} %", "#1B7A43"),
    (kpi_col3, "📈", "F1-score", f"{MODEL_METRICS['f1_score']*100:.1f} %", "#55605A"),
    (kpi_col4, "🗂️", "Nombre de variables", str(MODEL_METRICS["nb_variables"]), "#1C2420"),
]

for col, icon, label, value, accent in kpi_data:
    with col:
        st.markdown(
            f"""
            <div class="kpi-card" style="--kpi-accent:{accent};">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.write("")


# ----------------------------------------------------------------------------
# FORMULAIRE DE SAISIE (SIDEBAR)
# ----------------------------------------------------------------------------
st.sidebar.markdown('<p class="sidebar-title">📋 Paramètres de l\'échantillon</p>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<p class="sidebar-desc">Ajustez les curseurs selon l\'analyse du laboratoire, puis lancez la prédiction.</p>',
    unsafe_allow_html=True,
)

valeurs_saisies = {}
with st.sidebar.form("formulaire_prediction"):
    for feature in FEATURES:
        mini, maxi, defaut, pas = FEATURE_RANGES[feature]
        valeurs_saisies[feature] = st.slider(
            f"{FEATURE_ICONS[feature]} {FEATURE_LABELS[feature]}",
            min_value=float(mini),
            max_value=float(maxi),
            step=float(pas),
            key=SLIDER_KEYS[feature],
        )
    lancer = st.form_submit_button("🔍 Lancer la prédiction", use_container_width=True)

st.sidebar.button(
    "♻️ Réinitialiser",
    on_click=reinitialiser_parametres,
    use_container_width=True,
)


# ----------------------------------------------------------------------------
# LOGIQUE DE PRÉDICTION (inchangée)
# ----------------------------------------------------------------------------
def predire(valeurs: dict):
    X = pd.DataFrame([[valeurs[f] for f in FEATURES]], columns=FEATURES)
    X_scaled = scaler.transform(X)
    classe_idx = modele.predict(X_scaled)[0]
    probas = modele.predict_proba(X_scaled)[0]
    return CLASS_ORDER[classe_idx], probas, X


def generer_analyse(valeurs: dict, classe: str) -> list:
    """Génère une explication lisible à partir des valeurs saisies (règles simples,
    n'affecte pas la prédiction du modèle — à but pédagogique uniquement)."""
    points = []
    p2o5 = valeurs["p2o5_pct"]
    if p2o5 > 31:
        points.append(("✅", "Forte teneur en P₂O₅ (> 31 %)"))
    elif p2o5 >= 27:
        points.append(("✅", "Teneur en P₂O₅ modérée (27–31 %)"))
    else:
        points.append(("⚠️", "Faible teneur en P₂O₅ (< 27 %)"))

    for feat, label in [("silice_pct", "silice"), ("carbonate_pct", "carbonate"), ("fer_pct", "fer")]:
        mini, maxi, _, _ = FEATURE_RANGES[feat]
        position = (valeurs[feat] - mini) / (maxi - mini)
        if position < 0.35:
            niveau, emoji = "faible", "✅"
        elif position < 0.65:
            niveau, emoji = "modéré", "✅"
        else:
            niveau, emoji = "élevé", "⚠️"
        points.append((emoji, f"Taux de {label} {niveau} ({valeurs[feat]:.2f} %)"))

    return points


def generer_id_echantillon(compteur: int) -> str:
    """Génère un identifiant automatique au format OCP-AAAAMMJJ-XXX."""
    return f"OCP-{datetime.now().strftime('%Y%m%d')}-{str(compteur).zfill(3)}"


def generer_rapport_pdf(echantillon_id, timestamp_str, valeurs, classe, info, probabilites) -> bytes:
    """Construit un rapport PDF synthétique (paramètres, classe, probabilités,
    recommandation, date/heure) à partir du résultat déjà calculé par le modèle."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="Rapport Qualité Phosphate")
    styles = getSampleStyleSheet()
    elements = []

    if os.path.exists(LOGO_PATH):
        try:
            from reportlab.platypus import Image as RLImage
            elements.append(RLImage(LOGO_PATH, width=80, height=80))
            elements.append(Spacer(1, 8))
        except Exception:
            pass

    elements.append(Paragraph("Rapport de Prédiction — Qualité du Phosphate", styles["Title"]))
    elements.append(Paragraph(f"OCP Group &nbsp;•&nbsp; {timestamp_str}", styles["Normal"]))
    elements.append(Spacer(1, 14))

    elements.append(Paragraph(f"Échantillon : {echantillon_id}", styles["Heading2"]))
    elements.append(Paragraph(f"Classe prédite : {classe} — {info['titre']}", styles["Normal"]))
    elements.append(Paragraph(f"Destination recommandée : {info['destination']}", styles["Normal"]))
    confiance_pct = probabilites[CLASS_ORDER.index(classe)] * 100
    elements.append(Paragraph(f"Confiance du modèle : {confiance_pct:.1f} %", styles["Normal"]))
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Paramètres saisis", styles["Heading2"]))
    data_param = [["Paramètre", "Valeur"]] + [
        [FEATURE_LABELS[f], f"{valeurs[f]:.2f}"] for f in FEATURES
    ]
    table_param = Table(data_param, colWidths=[280, 140])
    table_param.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B6E4F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E3E6E4")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F7F7")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(table_param)
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Probabilités par classe", styles["Heading2"]))
    data_proba = [["Classe", "Probabilité (%)"]] + [
        [c, f"{probabilites[i]*100:.1f}"] for i, c in enumerate(CLASS_ORDER)
    ]
    table_proba = Table(data_proba, colWidths=[280, 140])
    table_proba.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B6E4F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E3E6E4")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F7F7")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(table_proba)
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Recommandation", styles["Heading2"]))
    elements.append(Paragraph(info["recommandation"], styles["Normal"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# AFFICHAGE DU RÉSULTAT
# ----------------------------------------------------------------------------
if lancer:
    with st.spinner("🔎 Analyse en cours..."):
        time.sleep(0.4)  # purement visuel, n'affecte pas le calcul
        classe_predite, probabilites, X_saisie = predire(valeurs_saisies)

    info = CLASS_INFO[classe_predite]
    confiance = float(probabilites[CLASS_ORDER.index(classe_predite)])

    # --- Identifiant d'échantillon et horodatage ----------------------------
    echantillon_id, date_str, heure_str = enregistrer_prediction(classe_predite, confiance)
    timestamp_str = f"{date_str} {heure_str}"

    # --- Carte résultat principale ------------------------------------------
    st.markdown(
        f"""
        <div class="result-card" style="--res-color:{info['couleur']}; --res-bg:{info['couleur_fond']};">
            <p class="result-title">{info['icone']} {info['titre']}</p>
            <p class="result-desc">{info['description']}</p>
            <p class="result-meta">
                <b>Destination :</b> {info['destination']} &nbsp;|&nbsp;
                <b>{echantillon_id}</b> &nbsp;|&nbsp; {timestamp_str}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # --- Informations de l'échantillon -----------------------------------------
    st.markdown(
        f"""
        <div class="ocp-card">
            <b>🧾 Informations de l'échantillon</b>
            <div class="param-row" style="margin-top:0.6rem;">
                <span class="param-name">📅 Date</span><span class="param-value">{date_str}</span>
            </div>
            <div class="param-row">
                <span class="param-name">🕒 Heure</span><span class="param-value">{heure_str}</span>
            </div>
            <div class="param-row">
                <span class="param-name">🆔 Identifiant</span><span class="param-value">{echantillon_id}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # --- Jauge de confiance (Plotly Gauge Chart) -------------------------------
    st.markdown("**🎯 Confiance du modèle**")
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confiance * 100,
        number={"suffix": " %", "font": {"size": 42, "color": info["couleur"]}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#55605A"},
            "bar": {"color": info["couleur"], "thickness": 0.3},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#FBEAE8"},
                {"range": [50, 80], "color": "#FBF2E4"},
                {"range": [80, 100], "color": "#E9F5EF"},
            ],
        },
    ))
    fig_gauge.update_layout(
        height=260,
        margin=dict(l=30, r=30, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#1C2420"),
        transition=dict(duration=600, easing="cubic-in-out"),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    if confiance >= 0.8:
        niveau_confiance = "Très fiable"
        st.success(f"✅ {niveau_confiance}")
    elif confiance >= 0.5:
        niveau_confiance = "Moyennement fiable"
        st.warning(f"⚠️ {niveau_confiance}")
    else:
        niveau_confiance = "Prédiction incertaine"
        st.error(f"❌ {niveau_confiance} — vérifier l'échantillon")

    st.write("")

    # --- Conclusion automatique -----------------------------------------------
    st.markdown(
        f"""
        <div class="ocp-card" style="border-left:5px solid {info['couleur']};">
            <b>📝 Conclusion</b>
            <p style="margin-top:0.6rem; color:#3A423D; line-height:1.6;">
            Le modèle classe cet échantillon en catégorie <b>{classe_predite}</b> avec une
            confiance de <b>{confiance*100:.1f} %</b> ({niveau_confiance.lower()}).<br>
            {info['conclusion']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # --- Analyse automatique & Recommandation ---------------------------------
    col_analyse, col_recom = st.columns(2)

    with col_analyse:
        points = generer_analyse(valeurs_saisies, classe_predite)
        liste_html = "".join([f"<li>{emoji} {texte}</li>" for emoji, texte in points])
        st.markdown(
            f"""
            <div class="ocp-card" style="height:100%;">
                <b>🔎 Analyse automatique</b>
                <ul style="margin-top:0.6rem; color:#3A423D; line-height:1.9; list-style:none; padding-left:0;">
                    {liste_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_recom:
        st.markdown(
            f"""
            <div class="ocp-card" style="height:100%; border-left:5px solid {info['couleur']};">
                <b>💡 Recommandation</b>
                <p style="margin-top:0.6rem; color:#3A423D; line-height:1.6;">
                {info['recommandation']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # --- Probabilités sous forme de cartes ------------------------------------
    st.markdown("**🃏 Probabilités par classe**")
    pc1, pc2, pc3 = st.columns(3)
    for col, classe_c in zip([pc1, pc2, pc3], CLASS_ORDER):
        idx = CLASS_ORDER.index(classe_c)
        with col:
            st.markdown(
                f"""
                <div class="proba-card" style="border-left:5px solid {CLASS_INFO[classe_c]['couleur']};">
                    <div class="p-icon">{CLASS_INFO[classe_c]['icone']}</div>
                    <div class="p-value" style="color:{CLASS_INFO[classe_c]['couleur']};">
                        {probabilites[idx]*100:.1f} %
                    </div>
                    <div class="p-label">Classe {classe_c}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # --- Graphique Plotly des probabilités -------------------------------------
    st.markdown("**📊 Répartition des probabilités**")
    couleurs_barres = [CLASS_INFO[c]["couleur"] for c in CLASS_ORDER]
    fig = go.Figure(
        data=[
            go.Bar(
                x=CLASS_ORDER,
                y=probabilites * 100,
                marker_color=couleurs_barres,
                marker_line_width=0,
                text=[f"{v:.1f}%" for v in probabilites * 100],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(title="Probabilité (%)", range=[0, 100], gridcolor="#EDEFED"),
        xaxis=dict(title="Classe"),
        margin=dict(l=20, r=20, t=20, b=20),
        height=340,
        bargap=0.35,
        font=dict(family="Inter, sans-serif", color="#1C2420"),
        transition=dict(duration=500, easing="cubic-in-out"),
    )
    fig.update_traces(marker_pattern_shape="")
    st.plotly_chart(fig, use_container_width=True)

    st.write("")

    # --- Radar Chart des 8 variables saisies ------------------------------------
    st.markdown("**🕸️ Profil de l'échantillon (Radar Chart)**")
    radar_categories = [FEATURE_LABELS[f] for f in FEATURES]
    # normalisation 0-100 par rapport aux bornes du formulaire, pour rendre les
    # 8 variables (unités très différentes) comparables visuellement.
    valeurs_normalisees = []
    for f in FEATURES:
        mini, maxi, _, _ = FEATURE_RANGES[f]
        v = valeurs_saisies[f]
        norm = 100 * (v - mini) / (maxi - mini)
        valeurs_normalisees.append(norm)

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=valeurs_normalisees + [valeurs_normalisees[0]],
        theta=radar_categories + [radar_categories[0]],
        fill="toself",
        name="Échantillon saisi",
        line=dict(color=info["couleur"], width=2),
        fillcolor=info["couleur"],
        opacity=0.6,
    ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=True, gridcolor="#E3E6E4"),
            bgcolor="white",
        ),
        showlegend=False,
        height=440,
        margin=dict(l=60, r=60, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#1C2420", size=11),
        transition=dict(duration=500, easing="cubic-in-out"),
    )
    st.plotly_chart(fig_radar, use_container_width=True)
    st.caption("Valeurs normalisées (0–100 %) par rapport aux bornes de saisie de chaque paramètre.")

    st.write("")

    # --- Paramètres saisis ------------------------------------------------------
    st.markdown("**📄 Paramètres saisis**")
    param_cols = st.columns(4)
    for i, f in enumerate(FEATURES):
        with param_cols[i % 4]:
            st.markdown(
                f"""
                <div class="ocp-card" style="text-align:center; padding:1rem 0.6rem;">
                    <div style="font-size:1.4rem;">{FEATURE_ICONS[f]}</div>
                    <div style="font-size:0.8rem; color:var(--ocp-text-soft); margin-top:0.3rem;">
                        {FEATURE_LABELS[f]}
                    </div>
                    <div style="font-size:1.15rem; font-weight:800; color:var(--ocp-green-dark); margin-top:0.2rem;">
                        {valeurs_saisies[f]:.2f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # --- Comparaison avec les plages normales -----------------------------------
    st.markdown("**📏 Comparaison avec les plages normales**")
    lignes_normales = []
    for f in FEATURES:
        v = valeurs_saisies[f]
        lo, hi = NORMAL_RANGES[f]
        statut = "✅ Conforme" if lo <= v <= hi else "⚠️ Hors plage"
        lignes_normales.append({
            "Paramètre": f"{FEATURE_ICONS[f]} {FEATURE_LABELS[f]}",
            "Valeur saisie": round(v, 2),
            "Plage normale": f"{lo:g} – {hi:g}",
            "Statut": statut,
        })
    st.dataframe(pd.DataFrame(lignes_normales), use_container_width=True, hide_index=True)
    st.caption("Plages indicatives — à ajuster selon les spécifications qualité réelles de l'OCP.")

    st.write("")

    # --- Comparaison avec la moyenne du dataset ---------------------------------
    st.markdown("**📊 Comparaison avec la moyenne du dataset**")
    lignes_moyenne = []
    for f in FEATURES:
        v = valeurs_saisies[f]
        moy = DATASET_MEANS[f]
        ecart = v - moy
        tendance = "↑" if ecart > 0 else ("↓" if ecart < 0 else "→")
        lignes_moyenne.append({
            "Paramètre": f"{FEATURE_ICONS[f]} {FEATURE_LABELS[f]}",
            "Votre valeur": round(v, 2),
            "Moyenne dataset": round(moy, 2),
            "Écart": f"{tendance} {abs(ecart):.2f}",
        })
    st.dataframe(pd.DataFrame(lignes_moyenne), use_container_width=True, hide_index=True)
    st.caption("Moyennes indicatives — à remplacer par les moyennes réelles du jeu de données d'entraînement.")

    st.write("")

    # --- Export PDF ---------------------------------------------------------
    pdf_bytes = generer_rapport_pdf(
        echantillon_id, timestamp_str, valeurs_saisies, classe_predite, info, probabilites
    )
    st.download_button(
        label="📄 Télécharger le rapport PDF",
        data=pdf_bytes,
        file_name=f"rapport_{echantillon_id}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

else:
    st.info(
        "⬅️ Renseignez les paramètres de l'échantillon dans le panneau latéral "
        "puis cliquez sur **Lancer la prédiction**."
    )

st.write("")
st.write("")

# ----------------------------------------------------------------------------
# HISTORIQUE DES 10 DERNIÈRES PRÉDICTIONS
# ----------------------------------------------------------------------------
st.markdown("#### 🕓 Historique des dernières prédictions")
df_hist = charger_historique()
if not df_hist.empty:
    st.dataframe(df_hist, use_container_width=True, hide_index=True)
else:
    st.caption("Aucune prédiction enregistrée pour l'instant.")

st.write("")

# ----------------------------------------------------------------------------
# TABLEAU RÉCAPITULATIF DES CLASSES
# ----------------------------------------------------------------------------
st.markdown("#### 📚 Tableau des classes")
classes_df = pd.DataFrame(
    {
        "Classe": ["A", "B", "C"],
        "Qualité": ["Premium", "Standard", "Faible"],
        "Destination": ["Exportation", "Industrie locale", "Enrichissement"],
    }
)
st.dataframe(classes_df, use_container_width=True, hide_index=True)

st.write("")

# ----------------------------------------------------------------------------
# FONCTIONNEMENT DU MODÈLE — EXPLICATION SVM
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="ocp-card">
        <b>⚙️ Comment fonctionne le SVM ?</b>
        <p style="margin-top:0.6rem; color:#3A423D; line-height:1.6;">
        Le <b>SVM</b> (Support Vector Machine) recherche l'<b>hyperplan</b> séparant le mieux
        les différentes classes de phosphate (A, B, C) dans l'espace des 8 variables
        physico-chimiques normalisées. Il apprend, à partir des échantillons d'entraînement,
        quelles combinaisons de teneur en P₂O₅, silice, carbonate, fer, humidité,
        granulométrie, température de séchage et durée de broyage séparent le mieux les
        trois classes, en maximisant la marge entre elles. Pour un nouvel échantillon, le
        modèle calcule sa position par rapport à ces frontières puis estime, via
        <code>predict_proba()</code>, la probabilité d'appartenance à chaque classe.
        </p>
        <p style="text-align:center; margin-top:1rem; color:var(--ocp-text-soft); font-size:0.85rem;">
            ( classe A ) &nbsp;|&nbsp; hyperplan optimal &nbsp;|&nbsp; ( classe B ) &nbsp;|&nbsp; ( classe C )
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# ----------------------------------------------------------------------------
# INFORMATIONS DU PROJET
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="ocp-card">
        <b>🏭 Informations du projet</b>
        <p style="margin-top:0.6rem; color:#3A423D; line-height:1.6;">
        Projet réalisé dans le cadre d'un <b>stage d'initiation</b>.<br>
        <b>Entreprise :</b> OCP Group
        </p>
        <p style="margin-top:0.3rem; color:#3A423D;">
        <b>Technologies utilisées :</b> Python · Pandas · NumPy · Scikit-learn · Streamlit
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# PIED DE PAGE
# ----------------------------------------------------------------------------
st.markdown('<hr class="ocp-divider">', unsafe_allow_html=True)
st.markdown(
    """
    <div class="ocp-footer">
        <b>Projet de Stage d'Initiation</b><br>
        Développement d'une application de prédiction de la qualité du phosphate par Machine Learning<br>
        OCP Group • 2026
    </div>
    """,
    unsafe_allow_html=True,
)
