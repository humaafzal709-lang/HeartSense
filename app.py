import os

import streamlit as st
import pandas as pd

from ai_features import generate
from model import FEATURES, band, predict, synthetic_profile, train

st.set_page_config(page_title="HeartSense | AI Lab", page_icon="♥", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(115deg,#15334a,#087f8c);padding:1.6rem 2rem;
border-radius:18px;color:white;margin-bottom:1rem}
.hero h1{color:white!important;margin:0;font-size:2.5rem}
.hero p{margin:.35rem 0 0;color:#e0f4f5}
.eyebrow{font-size:.75rem;letter-spacing:.16em;font-weight:700;color:#b7e9ec}
</style>
<div class="hero"><div class="eyebrow">AI LAB · EDUCATIONAL DEMO</div>
<h1>♥ HeartSense</h1><p>Explore a heart-disease classifier and learn how its model works.</p></div>
""", unsafe_allow_html=True)
st.info("Educational prototype only. The score reflects patterns in a historical dataset. It cannot diagnose disease or predict future illness.")

@st.cache_resource
def get_model():
    return train()

def get_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:
        return None
    return key.strip() if isinstance(key, str) and key.strip() else None

model, selected, cv_scores, metrics, matrix = get_model()
tabs = st.tabs(["Risk Explorer", "AI Learning Studio", "Model Lab"])

PRESETS = {
    "Example A": [45, 0, 2, 120, 190, 0, 0, 155, 0, 0.5, 2, 0, 3],
    "Example B": [62, 1, 4, 150, 270, 1, 1, 115, 1, 2.0, 1, 2, 7],
}
LABELS = {
    "age": "Age (Years)", "sex": "Sex", "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)", "chol": "Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar Above 120 mg/dL", "restecg": "Resting ECG Result",
    "thalach": "Maximum Heart Rate (bpm)", "exang": "Exercise-Induced Angina",
    "oldpeak": "Exercise ST Depression", "slope": "Peak Exercise ST Slope",
    "ca": "Major Vessel Count", "thal": "Thallium Stress Test Result",
}
HELP = {
    "sex": "Sex as recorded in the source dataset.",
    "cp": "Chest pain categories from the Cleveland dataset.",
    "fbs": "Choose Yes if the recorded fasting blood sugar is above 120 mg/dL.",
    "restecg": "Recorded result of the resting electrocardiogram (ECG).",
    "exang": "Whether angina was recorded during exercise.",
    "oldpeak": "Recorded ST depression during exercise relative to rest.",
    "slope": "Slope of the ST segment at peak exercise.",
    "ca": "Number of major vessels observed in the dataset's fluoroscopy measure.",
    "thal": "Recorded thallium stress test category from the source dataset.",
}
CHOICES = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "No", 1: "Yes"}, "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "No", 1: "Yes"}, "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
BOUNDS = {"age": (18,100), "trestbps": (70,250), "chol": (80,650),
          "thalach": (50,230), "oldpeak": (0.0,8.0), "ca": (0,3)}

FIELD_GROUPS = [
    ("Profile and symptoms", "Basic information from the sample profile.",
     ["age", "sex", "cp"]),
    ("Resting measurements", "Enter the recorded measurements and ECG result.",
     ["trestbps", "chol", "fbs", "restecg"]),
    ("Exercise and test results", "Use the values recorded for the example.",
     ["thalach", "exang", "oldpeak", "slope", "ca", "thal"]),
]

def profile_field(field, default, form_id):
    key = "field_" + form_id + "_" + field
    if field in ("fbs", "exang"):
        return st.radio(LABELS[field], list(CHOICES[field]), index=list(CHOICES[field]).index(default),
                        format_func=CHOICES[field].get, horizontal=True, key=key, help=HELP.get(field))
    if field in CHOICES:
        options = list(CHOICES[field])
        return st.selectbox(LABELS[field], options, index=options.index(default),
                            format_func=CHOICES[field].get, key=key, help=HELP.get(field))
    lo, hi = BOUNDS[field]
    precision = {"format": "%.1f", "step": 0.1} if field == "oldpeak" else {}
    return st.number_input(LABELS[field], min_value=lo, max_value=hi,
                           value=default, key=key, help=HELP.get(field), **precision)

with tabs[0]:
    st.subheader("Explore a Sample Profile")
    st.caption("Choose a sample, adjust its values, then calculate the demo score. Use fictional data only.")
    source_cols = st.columns([3, 2], vertical_alignment="bottom")
    with source_cols[1]:
        if st.button("Generate Random Synthetic Profile", use_container_width=True):
            st.session_state["random_profile"] = synthetic_profile()
            st.session_state["random_version"] = st.session_state.get("random_version", 0) + 1
            st.session_state["starting_example"] = "Random synthetic"
    examples = list(PRESETS)
    if "random_profile" in st.session_state:
        examples.append("Random synthetic")
    with source_cols[0]:
        preset = st.selectbox("Starting Example", examples, key="starting_example")
    if preset == "Random synthetic":
        defaults = st.session_state["random_profile"]
        form_id = "random_" + str(st.session_state["random_version"])
    else:
        defaults = dict(zip(FEATURES, PRESETS[preset]))
        form_id = preset
    values = {}
    with st.form("profile_" + form_id):
        label = st.text_input("Fictional profile label (optional)", key="label_" + form_id,
                              placeholder="e.g. Sample Taylor",
                              help="Use a fictional label only. It is kept in this session.")
        for title, description, fields in FIELD_GROUPS:
            with st.container(border=True):
                st.markdown("#### " + title)
                st.caption(description)
                cols = st.columns(2)
                for i, field in enumerate(fields):
                    with cols[i % 2]:
                        values[field] = profile_field(field, defaults[field], form_id)
        submitted = st.form_submit_button("Calculate Demo Score", type="primary", use_container_width=True)
    if submitted:
        try:
            score = predict(model, values)
            st.session_state["score"] = score
            st.session_state["score_label"] = label.strip()
            st.session_state["score_source"] = preset
            st.session_state.pop("explanation", None)
        except ValueError as e:
            st.error(str(e))
    if "score" in st.session_state:
        score = st.session_state["score"]
        with st.container(border=True):
            st.markdown("### Latest calculated result")
            st.caption(st.session_state.get("score_label") or st.session_state.get("score_source", "Sample profile"))
            result_cols = st.columns(2)
            result_cols[0].metric("Demo model score", f"{score:.1%}")
            result_cols[1].metric("Display band", band(score))
            st.progress(float(score))
            st.caption("Bands use demo thresholds of 35% and 65%. Scores are not clinically calibrated. Recalculate after editing values.")

with tabs[1]:
    st.subheader("AI Learning Studio")
    st.write("Generate a plain-language explanation or practice question with Gemini.")
    key = get_key()
    if not key:
        st.warning("Gemini is not configured. Set GEMINI_API_KEY to enable live AI features.")
    topic = st.selectbox("Learning Topic", ["Recall", "ROC-AUC", "Confusion matrix", "Data leakage", "Model uncertainty"])
    if st.button("Explain Latest Score with Gemini", disabled=not key or "score" not in st.session_state):
        try:
            with st.spinner("Generating explanation…"):
                result = generate("explain", {"demo_band": band(st.session_state["score"])}, key)
            st.session_state["explanation"] = result.model_dump()
        except Exception:
            st.error("AI generation failed. Check the model and API availability, then try again.")
    if "explanation" in st.session_state:
        st.write(st.session_state["explanation"]["explanation"])
        st.caption(st.session_state["explanation"]["limitation"])
    if "score" not in st.session_state:
        st.caption("Calculate a score in Risk explorer to enable its explanation.")
    if st.button("Generate Practice Question", disabled=not key):
        try:
            with st.spinner("Creating question…"):
                st.session_state["quiz"] = generate("quiz", {"topic": topic}, key).model_dump()
        except Exception:
            st.error("AI generation failed. Please try again.")
    if "quiz" in st.session_state:
        q = st.session_state["quiz"]
        st.write(q["question"])
        answer = st.radio("Choose an answer", q["options"], index=None, key="answer_" + q["question"])
        if answer is not None:
            st.write("Correct." if answer == q["options"][q["correct_index"]] else "Try reviewing the explanation.")
            st.caption(q["rationale"])
    st.caption("Only the demo band or selected learning topic is sent to Gemini. AI explanations may contain errors.")

with tabs[2]:
    st.subheader("Model Lab")
    st.write("Models are compared by five-fold cross-validation on the training split. The selected model is evaluated on a separate 20% holdout.")
    st.bar_chart(pd.DataFrame({"Training CV ROC-AUC": cv_scores}))
    st.write("Selected model · **" + selected + "**")
    for label, value in metrics.items():
        st.metric(label, f"{value:.3f}")
    st.write("Holdout confusion matrix")
    st.dataframe(pd.DataFrame(matrix, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]))
    st.caption("Source: UCI Heart Disease, Cleveland subset. Missing values are imputed inside each training pipeline.")

st.divider()
st.caption("HeartSense · Student project · UCI Cleveland dataset · Educational use only")
