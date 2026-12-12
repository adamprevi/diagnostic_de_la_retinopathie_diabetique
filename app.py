import os
import unicodedata
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# ---------------- Configuration ----------------
st.set_page_config(
    page_title="DIT Retina AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent

# Chemins des modèles. Les variables d'environnement peuvent les remplacer.
RESNET_PATH = Path(os.getenv(
    "RESNET_MODEL_PATH",
    "/Users/ousseynoumor/Desktop/DIT/données_images/ANALYSE_DR_SORTIES/modeles/resnet50.keras"
))
EFFICIENTNET_PATH = Path(os.getenv(
    "EFFICIENTNET_MODEL_PATH",
    "/Users/ousseynoumor/Desktop/DIT/données_images/ANALYSE_DR_SORTIES/modeles/efficientnetb3.keras"
))


def find_existing_path(path):
    """Teste le chemin brut et ses variantes Unicode NFC/NFD."""
    raw = str(path)
    candidates = (
        Path(raw),
        Path(unicodedata.normalize("NFC", raw)),
        Path(unicodedata.normalize("NFD", raw)),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return Path(raw)


CLASS_NAMES = [
    "Grade 0 — Absence de rétinopathie détectée",
    "Grade 1 — Rétinopathie diabétique légère",
    "Grade 2 — Rétinopathie diabétique modérée",
    "Grade 3 — Rétinopathie diabétique sévère",
    "Grade 4 — Rétinopathie diabétique proliférante",
]
GRADE_COMMENTS = {
    0: ("Aucun signe de rétinopathie diabétique détecté par le modèle.",
        "La classe prédite est 0. Un examen ophtalmologique régulier reste recommandé chez les personnes diabétiques."),
    1: ("Aspect compatible avec une rétinopathie diabétique non proliférante légère.",
        "La classe prédite est 1. Un suivi ophtalmologique adapté est nécessaire pour surveiller une éventuelle évolution."),
    2: ("Aspect compatible avec une rétinopathie diabétique non proliférante modérée.",
        "La classe prédite est 2. Une évaluation par un professionnel de la santé oculaire est importante."),
    3: ("Aspect compatible avec une rétinopathie diabétique non proliférante sévère.",
        "La classe prédite est 3. Une évaluation ophtalmologique rapide est recommandée."),
    4: ("Aspect compatible avec une rétinopathie diabétique proliférante.",
        "La classe prédite est 4. Une évaluation ophtalmologique urgente est recommandée."),
}

st.markdown("""
<style>
:root { --navy:#073B4C; --teal:#0B8F91; --pale:#F3F8FA; }
.stApp { background: #F5F8FA; }
section[data-testid="stSidebar"] { background: #073B4C; }
section[data-testid="stSidebar"] * { color: white !important; }
.hero { background: linear-gradient(110deg,#073B4C,#0B777D); padding: 1.35rem 1.6rem;
        border-radius: 16px; color: white; margin-bottom: 1rem; }
.hero h1 { color:white; margin:0; font-size:2rem; }
.hero p { color:#E6F4F4; margin:.4rem 0 0 0; }
.panel { background:white; border:1px solid #E2EAF0; padding:1rem 1.1rem;
         border-radius:14px; }
.small-muted { color:#607482; font-size:.88rem; }
div[data-testid="stMetric"] { background:white; border:1px solid #E2EAF0;
    padding: .8rem; border-radius:12px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(path_string):
    path = find_existing_path(Path(path_string))
    if not path.is_file():
        return None
    return tf.keras.models.load_model(str(path), compile=False)


def preprocess_retina(image_rgb, size):
    """Prétraitement à harmoniser exactement avec le notebook d'entraînement."""
    resized = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)
    gamma = 1.0
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(enhanced, lut)

def model_input(processed_rgb, architecture):
    x = processed_rgb.astype("float32")
    if architecture == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        x = preprocess_input(x.copy())
    # EfficientNetB3 Keras intègre son propre rescaling : garder les pixels 0–255.
    return np.expand_dims(x, axis=0)

def predict(model, processed, architecture):
    x = model_input(processed, architecture)
    raw = np.asarray(model.predict(x, verbose=0))[0].astype(float)
    # Si le modèle retourne des logits, conversion softmax de sécurité.
    if np.any(raw < 0) or not np.isclose(raw.sum(), 1.0, atol=0.03):
        raw = tf.nn.softmax(raw).numpy()
    return raw

def grade_description(grade):
    title, advice = GRADE_COMMENTS[int(grade)]
    return title, advice

def make_pdf(image_bytes, rows, timestamp):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    import io
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.6*cm, leftMargin=1.6*cm)
    styles = getSampleStyleSheet()
    story = [Paragraph("DIT RETINA AI — Rapport d'analyse expérimentale", styles["Title"]),
             Paragraph(f"Date : {timestamp}", styles["Normal"]), Spacer(1, 12)]
    if image_bytes:
        story.append(RLImage(io.BytesIO(image_bytes), width=8*cm, height=6*cm, kind="proportional"))
        story.append(Spacer(1, 10))
    data = [["Modèle", "Grade prédit", "Score du modèle"]]
    for r in rows:
        data.append([r["model"], f'Grade {r["grade"]}', f'{r["score"]:.1%}'])
    table = Table(data, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#073B4C")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#CBD5E1")),
        ("PADDING",(0,0),(-1,-1),7),
    ]))
    story += [table, Spacer(1, 12),
        Paragraph("Ce document présente des sorties de modèles d'intelligence artificielle à visée expérimentale. "
                  "Le score affiché n'est pas une probabilité clinique calibrée. Ce résultat ne constitue pas un diagnostic "
                  "et ne remplace pas l'examen d'un ophtalmologiste.", styles["BodyText"])]
    doc.build(story)
    return buffer.getvalue()

# ---------------- Sidebar / Branding ----------------
logo_path = ROOT / "logo_dit.webp"
with st.sidebar:
    if logo_path.exists():
        st.image(str(logo_path), use_container_width=True)
    st.markdown("## DIT RETINA AI")
    page = st.radio("Navigation", ["Tableau de bord", "Nouvelle analyse", "Historique", "Guide des grades", "À propos"])
    st.markdown("---")
    st.caption("Prototype de recherche — DIT")

st.markdown("""
<div class="hero">
  <h1>DIT RETINA AI</h1>
  <p>Plateforme expérimentale d'analyse et de classification de la rétinopathie diabétique</p>
</div>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "analysis" not in st.session_state:
    st.session_state.analysis = None

if page == "Tableau de bord":
    st.subheader("Espace d'analyse")
    c1, c2, c3 = st.columns(3)
    c1.metric("Modèles intégrés", "2", "ResNet50 + EfficientNetB3")
    c2.metric("Niveaux étudiés", "5", "Grades 0 à 4")
    c3.metric("Analyses de cette session", str(len(st.session_state.history)))
    st.markdown('<div class="panel"><b>Bienvenue sur DIT RETINA AI</b><p>Importez une photographie du fond d’œil, visualisez le prétraitement puis comparez les sorties des deux modèles.</p><p class="small-muted">Les images restent dans la session de travail et ne sont pas enregistrées sur un serveur par cette application.</p></div>', unsafe_allow_html=True)
    st.info("Important : outil expérimental d'aide à l'analyse. Il ne doit pas être utilisé seul pour établir un diagnostic médical.")

elif page == "Nouvelle analyse":
    st.subheader("Importer une photographie du fond d'œil")
    uploaded = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded is not None:
        try:
            pil = Image.open(uploaded).convert("RGB")
            original = np.asarray(pil)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Image originale**")
                st.image(original, use_container_width=True)
            with col2:
                st.markdown("**Image après prétraitement**")
                # aperçu en 300x300 ; chaque modèle est ensuite redimensionné à sa taille d'entrée.
                preview = preprocess_retina(original, (300, 300))
                st.image(preview, use_container_width=True)
            st.caption("Prétraitement affiché : redimensionnement, filtre gaussien et CLAHE. Gamma = 1,0.")
            if st.button("Lancer l'analyse avec les deux modèles", type="primary", use_container_width=True):
                resnet = load_model(str(RESNET_PATH))
                efficient = load_model(str(EFFICIENTNET_PATH))
                missing = []
                if resnet is None: missing.append(f"ResNet50 : {RESNET_PATH}")
                if efficient is None: missing.append(f"EfficientNetB3 : {EFFICIENTNET_PATH}")
                if missing:
                    st.error("Modèle(s) introuvable(s). Placez les fichiers .keras dans le dossier models/.\n\n" + "\n".join(missing))
                else:
                    with st.spinner("Analyse des images en cours…"):
                        p_res = preprocess_retina(original, (224, 224))
                        p_eff = preprocess_retina(original, (300, 300))
                        prob_res = predict(resnet, p_res, "resnet50")
                        prob_eff = predict(efficient, p_eff, "efficientnetb3")
                        if len(prob_res) != 5 or len(prob_eff) != 5:
                            st.error("Les modèles doivent chacun retourner exactement 5 scores, correspondant aux grades 0 à 4.")
                        else:
                            results = []
                            for name, probs in [("ResNet50", prob_res), ("EfficientNetB3", prob_eff)]:
                                g = int(np.argmax(probs))
                                results.append({"model": name, "grade": g, "score": float(probs[g]), "probs": probs.tolist()})
                            st.session_state.analysis = {
                                "filename": uploaded.name,
                                "original": original,
                                "processed_resnet": p_res,
                                "processed_eff": p_eff,
                                "results": results,
                                "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M"),
                                "image_bytes": uploaded.getvalue(),
                            }
                            st.session_state.history.insert(0, {
                                "id": datetime.now().timestamp(),
                                "filename": uploaded.name,
                                "timestamp": st.session_state.analysis["timestamp"],
                                "results": results,
                            })
            analysis = st.session_state.analysis
            if analysis:
                st.markdown("---")
                st.subheader("Résultats des modèles")
                cols = st.columns(2)
                for col, result in zip(cols, analysis["results"]):
                    with col:
                        st.markdown(f"### {result['model']}")
                        st.metric("Grade prédit", f"Grade {result['grade']}", f"Score du modèle : {result['score']:.1%}")
                        title, advice = grade_description(result["grade"])
                        st.write(title)
                        st.info(advice)
                        frame = pd.DataFrame({"Grade": [f"Grade {i}" for i in range(5)], "Score": result["probs"]})
                        st.bar_chart(frame.set_index("Grade"))
                if analysis["results"][0]["grade"] == analysis["results"][1]["grade"]:
                    st.success("Les deux modèles prédisent le même grade.")
                else:
                    st.warning("Les deux modèles ne donnent pas le même grade. Une revue par un spécialiste est particulièrement importante.")
                pdf = make_pdf(analysis["image_bytes"], analysis["results"], analysis["timestamp"])
                st.download_button("Télécharger le rapport PDF", pdf, file_name="rapport_DIT_Retina_AI.pdf", mime="application/pdf")
                if st.button("Supprimer cette image et réinitialiser l'analyse"):
                    st.session_state.analysis = None
                    st.rerun()
        except Exception as e:
            st.error(f"Impossible de lire ou traiter cette image : {e}")

elif page == "Historique":
    st.subheader("Historique de la session")
    st.caption("Historique temporaire : il est effacé à la fermeture ou au redémarrage de la session.")
    if not st.session_state.history:
        st.info("Aucune analyse dans cette session.")
    else:
        for item in list(st.session_state.history):
            with st.container(border=True):
                c1, c2, c3 = st.columns([3, 2, 1])
                c1.write(f"**{item['filename']}**")
                c1.caption(item["timestamp"])
                c2.write(" | ".join(f"{r['model']} : grade {r['grade']} ({r['score']:.1%})" for r in item["results"]))
                if c3.button("Supprimer", key=f"del_{item['id']}"):
                    st.session_state.history = [x for x in st.session_state.history if x["id"] != item["id"]]
                    st.rerun()
        if st.button("Vider tout l'historique"):
            st.session_state.history = []
            st.session_state.analysis = None
            st.rerun()

elif page == "Guide des grades":
    st.subheader("Guide indicatif des cinq grades")
    for i, name in enumerate(CLASS_NAMES):
        with st.container(border=True):
            st.markdown(f"### {name}")
            st.write(GRADE_COMMENTS[i][0])
            st.caption(GRADE_COMMENTS[i][1])
    st.warning("Les descriptions sont indicatives. Vérifiez leur correspondance avec les définitions exactes des annotations APTOS/FDR26 utilisées pendant l'entraînement.")

elif page == "À propos":
    st.subheader("À propos de la plateforme")
    st.write("Cette plateforme de diagnostic assisté de la rétinopathie diabétique a été développée à l’issue de notre formation au Dakar Institute of Technology (DIT).")
    st.write("Elle s'appuie sur deux architectures de Deep Learning, ResNet50 et EfficientNetB3, pour analyser des photographies du fond d'œil et proposer une classification expérimentale en cinq grades.")
    st.info("Cette plateforme est un prototype académique et un outil d'aide à la recherche. Elle ne constitue pas un dispositif médical validé, ne remplace pas un ophtalmologiste et ne doit pas guider seule une décision de prise en charge.")
    st.caption("Les scores affichés correspondent aux sorties des modèles. Ils ne doivent pas être interprétés comme des niveaux de certitude clinique sans étude de calibration et validation externe.")
