"""
=============================================================================
SMART HEALTHCARE PREDICTION SYSTEM — DIABETES RISK ASSESSMENT
app.py — Streamlit Web Application (Minimal Light-White Theme)
Run: streamlit run app.py
=============================================================================
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="DiabetesRisk AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Minimal Light-White CSS Theme ---
st.markdown("""
<style>
    /* Main container and background */
    .main {
        background: #ffffff;
    }
    .stApp {
        background: #fafafa;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #e8e8e8;
        box-shadow: none;
    }
    
    /* Typography */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        color: #1e1e1e;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-weight: 500 !important;
        color: #111111 !important;
        letter-spacing: -0.02em;
    }
    
    h1 {
        font-size: 2.2rem !important;
        font-weight: 600 !important;
    }
    
    h2 {
        font-size: 1.5rem !important;
        font-weight: 500 !important;
    }
    
    h3 {
        font-size: 1.25rem !important;
        font-weight: 500 !important;
    }
    
    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #eaeaea;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.02);
    }
    
    div[data-testid="stMetric"] label {
        color: #6c6c6c !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        font-weight: 500;
    }
    
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #111111 !important;
        font-size: 1.75rem !important;
        font-weight: 600 !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: #111111 !important;
        color: white !important;
        border: none !important;
        border-radius: 40px !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        padding: 0.5rem 1.5rem !important;
        transition: all 0.2s ease !important;
        box-shadow: none !important;
    }
    
    .stButton > button:hover {
        background: #333333 !important;
        transform: translateY(-1px) !important;
    }
    
    /* Selectbox, slider styling */
    .stSelectbox div[data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1px solid #e0e0e0 !important;
        border-radius: 12px !important;
        color: #111111 !important;
        box-shadow: none !important;
    }
    
    .stSlider div[data-baseweb="slider"] {
        padding-top: 1rem;
    }
    
    /* Details / expander */
    details {
        background: #ffffff !important;
        border: 1px solid #eaeaea !important;
        border-radius: 12px !important;
        padding: 0.5rem 1rem !important;
    }
    
    /* Horizontal rule */
    hr {
        border-color: #ececec !important;
        opacity: 1;
        margin: 1rem 0;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        border-bottom: 1px solid #eaeaea;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-weight: 500;
        color: #6c6c6c;
    }
    
    .stTabs [aria-selected="true"] {
        color: #111111;
        border-bottom: 2px solid #111111;
    }
    
    /* Info, warning, error boxes */
    .stAlert {
        border-radius: 12px;
        border-left-width: 4px;
        background-color: #fefefe;
    }
    
    /* Dataframes */
    .stDataFrame {
        border: 1px solid #eaeaea;
        border-radius: 12px;
    }
    
    /* Code blocks */
    .stCodeBlock {
        background: #f5f5f5;
        border-radius: 12px;
        border: none;
    }
    
    /* Caption and small text */
    .caption, .stCaption {
        color: #8c8c8c;
        font-size: 0.75rem;
    }
    
    /* Custom container for empty state */
    .empty-state {
        text-align: center;
        padding: 3rem 2rem;
        background: #ffffff;
        border: 1px solid #ececec;
        border-radius: 20px;
        color: #8c8c8c;
    }
    
    /* Sidebar text adjustments */
    [data-testid="stSidebar"] .stMarkdown p {
        color: #4a4a4a;
    }
    
    /* Divider in sidebar */
    [data-testid="stSidebar"] hr {
        margin: 1.5rem 0;
    }
    
    /* Risk result cards */
    .risk-card {
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        text-align: center;
        border: 1px solid #eaeaea;
        background: #ffffff;
        box-shadow: 0 2px 8px rgba(0,0,0,0.02);
    }
    
    .risk-card-header {
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .risk-card-subtext {
        font-size: 0.9rem;
        color: #6c6c6c;
    }
    
    /* Probability bars container */
    .prob-bar {
        background: #ffffff;
        border: 1px solid #eaeaea;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    
    .footer {
        text-align: center;
        color: #8c8c8c;
        font-size: 0.7rem;
        padding: 2rem 0 0.5rem;
        border-top: 1px solid #ececec;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL ARTIFACTS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_artifacts():
    model      = joblib.load('models/best_model.pkl')
    scaler     = joblib.load('models/scaler.pkl')
    feat_names = joblib.load('models/feature_names.pkl')
    feat_imp   = pd.read_csv('models/feature_importance.csv', index_col=0) \
                 if os.path.exists('models/feature_importance.csv') else None
    comp_df    = pd.read_csv('models/model_comparison.csv') \
                 if os.path.exists('models/model_comparison.csv') else None
    return model, scaler, feat_names, feat_imp, comp_df

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — PATIENT INPUT
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:0.2rem 0 0.5rem;'>
        <span style='font-size:2rem;'>🩺</span>
        <h2 style='margin:0.2rem 0 0; font-weight:600;'>DiabetesRisk AI</h2>
        <p style='color:#6c6c6c; font-size:0.75rem;'>Smart Healthcare Prediction</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Patient Parameters")
    st.markdown("*Fill all fields, then click **Predict** on the main panel.*")
    st.markdown("---")

    age_map = {
        1:"18–24", 2:"25–29", 3:"30–34", 4:"35–39", 5:"40–44",
        6:"45–49", 7:"50–54", 8:"55–59", 9:"60–64", 10:"65–69",
        11:"70–74", 12:"75–79", 13:"80+"
    }

    # ── Demographics ──────────────────────────────────────────────────────────
    st.markdown("#### Demographics")
    Age = st.selectbox("Age Group", list(age_map.keys()),
                        format_func=lambda x: age_map[x], index=7)
    Sex = st.selectbox("Sex", [0, 1],
                        format_func=lambda x: "Female" if x == 0 else "Male")
    Education = st.selectbox("Education Level", [1,2,3,4,5,6],
                              format_func=lambda x: {
                                  1:"Never / Kindergarten", 2:"Grades 1–8",
                                  3:"Grades 9–11",          4:"Grade 12 / GED",
                                  5:"College 1–3 years",    6:"College 4+ years"
                              }[x], index=4)
    Income = st.selectbox("Household Income", [1,2,3,4,5,6,7,8],
                           format_func=lambda x: {
                               1:"< $10K", 2:"$10–15K", 3:"$15–20K", 4:"$20–25K",
                               5:"$25–35K", 6:"$35–50K", 7:"$50–75K", 8:"> $75K"
                           }[x], index=5)
    st.markdown("---")

    # ── Clinical Indicators ───────────────────────────────────────────────────
    st.markdown("#### Clinical Indicators")
    HighBP    = st.selectbox("High Blood Pressure Diagnosed",
                              [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    HighChol  = st.selectbox("High Cholesterol Diagnosed",
                              [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    CholCheck = st.selectbox("Cholesterol Check in Past 5 Years",
                              [0, 1], format_func=lambda x: "No" if x==0 else "Yes", index=1)
    BMI       = st.slider("Body Mass Index (BMI)", 10.0, 60.0, 26.0, step=0.5)
    Stroke    = st.selectbox("History of Stroke",
                              [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    HeartDiseaseorAttack = st.selectbox("Heart Disease or Heart Attack",
                                         [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    st.markdown("---")

    # ── Lifestyle ─────────────────────────────────────────────────────────────
    st.markdown("#### Lifestyle")
    Smoker           = st.selectbox("Smoked ≥ 100 Cigarettes (lifetime)",
                                     [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    PhysActivity     = st.selectbox("Physical Activity in Past Month",
                                     [0, 1], format_func=lambda x: "No" if x==0 else "Yes", index=1)
    Fruits           = st.selectbox("Fruit Intake ≥ 1 per Day",
                                     [0, 1], format_func=lambda x: "No" if x==0 else "Yes", index=1)
    Veggies          = st.selectbox("Vegetable Intake ≥ 1 per Day",
                                     [0, 1], format_func=lambda x: "No" if x==0 else "Yes", index=1)
    HvyAlcoholConsump= st.selectbox("Heavy Alcohol Consumption",
                                     [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    st.markdown("---")

    # ── General Health ────────────────────────────────────────────────────────
    st.markdown("#### General Health")
    AnyHealthcare = st.selectbox("Any Healthcare Coverage",
                                  [0, 1], format_func=lambda x: "No" if x==0 else "Yes", index=1)
    NoDocbcCost   = st.selectbox("Avoided Doctor Due to Cost (past year)",
                                  [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    GenHlth    = st.slider("General Health Rating  (1=Excellent → 5=Poor)", 1, 5, 3)
    MentHlth   = st.slider("Poor Mental Health Days (past 30 days)", 0, 30, 0)
    PhysHlth   = st.slider("Poor Physical Health Days (past 30 days)", 0, 30, 0)
    DiffWalk   = st.selectbox("Difficulty Walking or Climbing Stairs",
                               [0, 1], format_func=lambda x: "No" if x==0 else "Yes")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PANEL
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='text-align:center; padding:1rem 0 0.5rem;'>
    <h1 style='font-size:2.2rem; font-weight:600; margin-bottom:0.2rem;'>
        Smart Diabetes Risk Assessment
    </h1>
    <p style='color:#6c6c6c; font-size:0.9rem;'>
        Ensemble Machine Learning · CDC BRFSS 2015 · 253,680 Patient Records
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Model availability check ──────────────────────────────────────────────────
if not os.path.exists('models/best_model.pkl'):
    st.error("⚠️ Model not found. Run `python train_models.py` first.")
    st.code("python train_models.py", language="bash")
    st.stop()

model, scaler, FEATURE_NAMES, feat_imp_df, comp_df = load_artifacts()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Risk Prediction", "Model Performance", "About"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_hdr, col_btn = st.columns([4, 1])
    with col_hdr:
        st.markdown("### Patient Risk Prediction")
        st.markdown("*Configure all parameters in the sidebar, then run the prediction.*")
    with col_btn:
        st.write("")
        predict_btn = st.button("Predict Risk →", use_container_width=True)

    if predict_btn:
        # ── Build feature vector in exact training column order ────────────────
        all_inputs = {
            'HighBP':                HighBP,
            'HighChol':              HighChol,
            'CholCheck':             CholCheck,
            'BMI':                   BMI,
            'Smoker':                Smoker,
            'Stroke':                Stroke,
            'HeartDiseaseorAttack':  HeartDiseaseorAttack,
            'PhysActivity':          PhysActivity,
            'Fruits':                Fruits,
            'Veggies':               Veggies,
            'HvyAlcoholConsump':     HvyAlcoholConsump,
            'AnyHealthcare':         AnyHealthcare,
            'NoDocbcCost':           NoDocbcCost,
            'GenHlth':               GenHlth,
            'MentHlth':              MentHlth,
            'PhysHlth':              PhysHlth,
            'DiffWalk':              DiffWalk,
            'Sex':                   Sex,
            'Age':                   Age,
            'Education':             Education,
            'Income':                Income,
}

        input_df = pd.DataFrame([[all_inputs[f] for f in FEATURE_NAMES]],
                         columns=FEATURE_NAMES)
        input_sc   = scaler.transform(input_df)
        prediction = int(model.predict(input_sc)[0])
        probs      = model.predict_proba(input_sc)[0]

        # ── Class styling (light theme) ──────────────────────────────────────
        CLASS_INFO = {
            0: {
                'label':    'Non-Diabetic',
                'icon':     '✅',
                'color':    '#2c7a4d',
                'bg':       '#f0faf4',
                'border':   '#c6e0d4',
                'headline': 'Low Risk — No Diabetes Indicators Detected',
                'summary':  'Your health profile does not currently indicate diabetes. '
                            'Continue your healthy lifestyle and routine check-ups.',
            },
            1: {
                'label':    'Pre-Diabetic',
                'icon':     '⚠️',
                'color':    '#b45a1c',
                'bg':       '#fff8ed',
                'border':   '#ffe4b5',
                'headline': 'Elevated Risk — Pre-Diabetic Indicators Detected',
                'summary':  'Your profile shows early warning signs. Timely lifestyle '
                            'changes can prevent progression to Type-2 diabetes.',
            },
            2: {
                'label':    'Diabetic',
                'icon':     '🔴',
                'color':    '#b91c1c',
                'bg':       '#fef2f2',
                'border':   '#fecaca',
                'headline': 'High Risk — Diabetic Indicators Detected',
                'summary':  'Your profile strongly indicates diabetes. Please consult '
                            'a healthcare professional as soon as possible.',
            },
        }
        info = CLASS_INFO[prediction]

        # ── Result card ──────────────────────────────────────────────────────
        st.markdown(f"""
        <div class="risk-card" style="background:{info['bg']}; border-color:{info['border']};">
            <div class="risk-card-header" style="color:{info['color']};">
                {info['icon']} {info['headline']}
            </div>
            <div class="risk-card-subtext">{info['summary']}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Probabilities + Patient Summary ───────────────────────────────────
        col_prob, col_summary = st.columns(2)
        bar_colors    = ['#2c7a4d', '#b45a1c', '#b91c1c']
        class_labels  = ['Non-Diabetic', 'Pre-Diabetic', 'Diabetic']

        with col_prob:
            st.markdown("#### Class Probabilities")
            for i, (lbl, prob) in enumerate(zip(class_labels, probs)):
                pct      = prob * 100
                is_pred  = (i == prediction)
                border   = f"2px solid {bar_colors[i]}" if is_pred else "1px solid #eaeaea"
                fw       = "600" if is_pred else "400"
                clr      = "#111111" if is_pred else "#6c6c6c"
                prefix   = "• " if is_pred else ""
                st.markdown(f"""
                <div class="prob-bar" style="border:{border};">
                    <div style='display:flex; justify-content:space-between; font-size:0.85rem; font-weight:{fw}; color:{clr}; margin-bottom:0.4rem;'>
                        <span>{prefix}{lbl}</span>
                        <span style='color:{bar_colors[i]}; font-weight:500;'>{pct:.1f}%</span>
                    </div>
                    <div style='background:#f0f0f0; border-radius:40px; height:6px; overflow:hidden;'>
                        <div style='height:100%; width:{pct:.1f}%; background:{bar_colors[i]}; border-radius:40px;'></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with col_summary:
            st.markdown("#### Patient Summary")
            bmi_cat = ("Underweight" if BMI < 18.5 else
                       "Normal"      if BMI < 25.0 else
                       "Overweight"  if BMI < 30.0 else "Obese")
            health_label = ("Excellent" if GenHlth == 1 else "Very Good" if GenHlth == 2
                            else "Good" if GenHlth == 3 else "Fair" if GenHlth == 4 else "Poor")
            st.metric("BMI",              f"{BMI:.1f}  ({bmi_cat})")
            st.metric("Age Group",        age_map[Age])
            st.metric("Blood Pressure",   "High"    if HighBP        else "Normal")
            st.metric("Cholesterol",      "High"    if HighChol      else "Normal")
            st.metric("Physical Activity","Inactive" if not PhysActivity else "Active")
            st.metric("General Health",   f"{health_label} ({GenHlth}/5)")

        st.markdown("---")

        # ── Clinical Recommendations ───────────────────────────────────────────
        st.markdown("### Clinical Recommendations")

        if prediction == 0:
            c1, c2 = st.columns(2)
            with c1:
                st.success("""
**✅ Maintain Healthy Habits**
- At least 150 min moderate exercise per week
- Balanced diet: vegetables, whole grains, lean protein
- Maintain BMI between 18.5 and 24.9
- Avoid smoking and limit alcohol
                """)
            with c2:
                st.info("""
**📅 Preventive Screening Schedule**
- Annual physical examination
- Blood pressure and cholesterol check yearly
- Fasting blood glucose every 3 years (if age > 45)
- Keep up healthcare coverage
                """)

        elif prediction == 1:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.warning("""
**🏃 Start Exercising**
- 150+ min moderate aerobic activity per week
- Add resistance/strength training 2× per week
- Take a 10-min walk after each meal
- Reduce sitting time — break every 30 min
                """)
            with c2:
                st.warning("""
**🥗 Dietary Changes**
- Cut refined carbohydrates and added sugars
- Increase fiber: legumes, vegetables, oats
- Target 5–7% body weight reduction
- Replace sugary drinks with water
                """)
            with c3:
                st.warning("""
**📅 Medical Follow-Up**
- HbA1c and fasting glucose every 6 months
- Blood pressure self-monitoring monthly
- Ask doctor about Diabetes Prevention Program
- Consider dietitian consultation
                """)

        else:   # Diabetic
            c1, c2, c3 = st.columns(3)
            with c1:
                st.error("""
**🏥 Seek Medical Care Now**
- Consult a GP or endocrinologist immediately
- Discuss medication options (Metformin / Insulin)
- Self-monitor blood glucose daily
- Target HbA1c below 7% (confirm with doctor)
                """)
            with c2:
                st.error("""
**⚠️ Monitor for Complications**
- Annual diabetic eye exam (retinopathy risk)
- Kidney function: eGFR + urine albumin yearly
- Foot examination at every clinical visit
- Cardiovascular risk assessment (statins?)
                """)
            with c3:
                st.error("""
**💊 Daily Management**
- Strict carbohydrate counting and meal planning
- Quit smoking — doubles cardiovascular risk
- Target blood pressure below 130/80 mmHg
- Stay well hydrated, avoid alcohol on empty stomach
                """)

        st.markdown("---")

        # ── Risk Factor Flags ─────────────────────────────────────────────────
        st.markdown("#### Identified Risk Factors")
        flags = []
        if HighBP:                flags.append("• **High Blood Pressure** — major independent diabetes risk factor")
        if HighChol:              flags.append("• **High Cholesterol** — linked to insulin resistance and CVD")
        if BMI >= 30:             flags.append(f"• **Obese BMI ({BMI:.1f})** — single strongest modifiable risk factor")
        elif BMI >= 25:           flags.append(f"• **Overweight BMI ({BMI:.1f})** — weight reduction recommended")
        if Smoker:                flags.append("• **Smoker** — raises diabetes risk by 30–40%")
        if not PhysActivity:      flags.append("• **Physically Inactive** — increases insulin resistance significantly")
        if GenHlth >= 4:          flags.append("• **Poor General Health** — associated with metabolic syndrome")
        if HeartDiseaseorAttack:  flags.append("• **Heart Disease History** — strong diabetes comorbidity")
        if Stroke:                flags.append("• **History of Stroke** — shares risk pathways with diabetes")
        if DiffWalk:              flags.append("• **Difficulty Walking** — indicates physical deconditioning")
        if HvyAlcoholConsump:     flags.append("• **Heavy Alcohol Use** — disrupts blood glucose regulation")
        if NoDocbcCost:           flags.append("• **Avoiding Doctor Due to Cost** — delays early detection")
        if not flags:
            flags.append("✅ No major risk factors identified — excellent health profile!")
        for flag in flags:
            st.markdown(f"- {flag}")

        # ── Disclaimer ────────────────────────────────────────────────────────
        st.markdown("---")
        st.caption(
            "**Disclaimer:** This tool is a clinical decision-support aid only. "
            "It is not a substitute for professional medical diagnosis or treatment. "
            "Always consult a qualified healthcare professional for medical advice."
        )

    else:
        # ── Placeholder before prediction ──────────────────────────────────────
        st.markdown("""
        <div class="empty-state">
            <div style='font-size:2.5rem; margin-bottom:0.5rem;'>🩺</div>
            <div style='font-size:1.2rem; font-weight:500; color:#111; margin-bottom:0.25rem;'>
                Configure Patient Parameters
            </div>
            <div style='font-size:0.85rem;'>
                Fill in all 21 health indicators in the sidebar,<br>
                then click <strong>Predict Risk →</strong>.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Model Performance Dashboard")
    st.markdown("*Results from training on CDC BRFSS 2015 — 253,680 records, 80/20 stratified split.*")

    # ── Comparison table ───────────────────────────────────────────────────────
    if comp_df is not None:
        st.markdown("#### Ensemble Model Comparison")
        styled = comp_df.style.highlight_max(
            subset=[c for c in comp_df.columns if comp_df[c].dtype == float],
            color='#e6f4ea'
        ).format({c: '{:.2f}' for c in comp_df.select_dtypes(include=['float']).columns})
        st.dataframe(styled, use_container_width=True, hide_index=True)

        best_row = comp_df.loc[comp_df['Pre-Diab Recall (%)'].idxmax()]
        st.success(
            f"**Best Model:** {best_row['Model']}  —  "
            f"Pre-Diabetic Recall: **{best_row['Pre-Diab Recall (%)']:.1f}%**  |  "
            f"Diabetic Recall: **{best_row['Diabetic Recall (%)']:.1f}%**  |  "
            f"Accuracy: **{best_row['Accuracy (%)']:.1f}%**"
        )
    else:
        st.info("Run `python train_models.py` to generate model comparison data.")

    st.markdown("---")
    col_fi, col_stats = st.columns(2)

    # ── Feature importance chart ───────────────────────────────────────────────
    with col_fi:
        st.markdown("#### Top Feature Importances (Random Forest)")
        if feat_imp_df is not None:
            top10  = feat_imp_df['importance'].nlargest(10)
            fig, ax = plt.subplots(figsize=(7, 5), facecolor='#ffffff')
            colors  = plt.cm.Greens(np.linspace(0.4, 0.85, len(top10)))[::-1]
            ax.barh(range(len(top10)), top10.values[::-1],
                    color=colors[::-1], edgecolor='none', height=0.65)
            ax.set_yticks(range(len(top10)))
            ax.set_yticklabels(top10.index[::-1], color='#333333', fontsize=9)
            ax.set_xlabel('Importance Score', color='#6c6c6c', fontsize=9)
            ax.set_facecolor('#ffffff')
            ax.tick_params(colors='#6c6c6c', labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor('#e0e0e0')
            ax.grid(axis='x', alpha=0.2, color='#e0e0e0')
            fig.patch.set_facecolor('#ffffff')
            for i, val in enumerate(top10.values[::-1]):
                ax.text(val + 0.002, i, f'{val:.3f}', va='center',
                        fontsize=7, color='#6c6c6c')
            st.pyplot(fig, use_container_width=True)
            plt.close()
        else:
            st.info("Run training to generate feature importances.")

    # ── Dataset stats ──────────────────────────────────────────────────────────
    with col_stats:
        st.markdown("#### Dataset & Training Summary")
        st.metric("Total Records",        "253,680")
        st.metric("Features",             "21 health indicators")
        st.metric("Training Samples",     "202,944  (80%)")
        st.metric("Test Samples",         "50,736   (20%)")
        st.metric("Class Balancing",      "SMOTE  —  50K Pre-D, 50K Diabetic")
        st.metric("Validation Strategy",  "Stratified 80/20 split")

        st.markdown("---")
        st.markdown("#### Original Class Distribution")
        dist = pd.DataFrame({
            'Class':   ['Non-Diabetic (0)', 'Pre-Diabetic (1)', 'Diabetic (2)'],
            'Records': [213703, 4631, 35346],
            'Pct':     ['84.24%', '1.83%', '13.93%'],
        })
        st.dataframe(dist, hide_index=True, use_container_width=True)

    st.markdown("---")

    # ── Saved chart images ─────────────────────────────────────────────────────
    st.markdown("#### Training Output Charts")
    img_col1, img_col2 = st.columns(2)
    if os.path.exists('model_comparison.png'):
        img_col1.image('model_comparison.png', caption='Model Comparison — All Metrics')
    else:
        img_col1.info("model_comparison.png not found — run training first.")
    if os.path.exists('confusion_matrices.png'):
        img_col2.image('confusion_matrices.png', caption='Confusion Matrices — All Models')
    else:
        img_col2.info("confusion_matrices.png not found — run training first.")

    if os.path.exists('eda_comprehensive.png'):
        st.markdown("#### EDA Dashboard")
        st.image('eda_comprehensive.png', caption='Exploratory Data Analysis — CDC BRFSS 2015')
    if os.path.exists('eda_boxplots.png'):
        st.image('eda_boxplots.png', caption='Key Health Indicators by Diabetes Class')
    if os.path.exists('eda_binary_features.png'):
        st.image('eda_binary_features.png', caption='Binary Feature Prevalence by Class')


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    col_about, col_classes = st.columns([3, 2])

    with col_about:
        st.markdown("""
### About This System

The **Smart Healthcare Prediction System** is a clinical decision-support tool
that uses an ensemble of five machine learning algorithms to stratify a patient's
diabetes risk into three clinically meaningful categories.

#### Dataset
| Property | Value |
|----------|-------|
| Source | CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 |
| Repository | UCI Machine Learning Repository |
| Records | 253,680 survey respondents |
| Features | 21 self-reported health indicators |
| Target | `Diabetes_012` — native 3-class label |

#### Models Implemented
| # | Model | Algorithm Family |
|---|-------|-----------------|
| 1 | Random Forest | Bagging |
| 2 | Gradient Boosting | Sequential Boosting |
| 3 | AdaBoost | Adaptive Boosting |
| 4 | Voting Classifier (Soft) | Meta-Ensemble |
| 5 | Stacking Classifier | Meta-Learner (Logistic Regression) |

#### Key Technical Decisions
- **SMOTE (50K / 50K)** — Oversampled Pre-Diabetic and Diabetic classes to address
  the severe 46:1 imbalance in the original data
- **Class Weights {0:1.0, 1:6.0, 2:3.0}** — Additional penalty weighting on
  minority classes inside Random Forest to further boost recall
- **Composite Score Selection** — Best model chosen by average of Pre-Diabetic
  and Diabetic recall, not overall accuracy, reflecting clinical priorities
- **StandardScaler** — All features normalized before training

#### Why Not Overall Accuracy?
In medical screening, a **false negative** (missing a sick patient) is far more
dangerous than a **false positive** (flagging a healthy patient for follow-up).
Overall accuracy is dominated by the Non-Diabetic majority class (84% of data)
and is therefore misleading. Minority-class recall is the correct metric.
        """)

    with col_classes:
        st.markdown("#### Risk Classifications")
        st.success("""
**Class 0 — Non-Diabetic**

No current indicators of diabetes.
Maintain healthy lifestyle and
attend annual check-ups.
        """)
        st.warning("""
**Class 1 — Pre-Diabetic**

Early metabolic dysfunction detected.
High reversibility with diet, exercise,
and lifestyle changes within 1–2 years.
        """)
        st.error("""
**Class 2 — Diabetic**

Active diabetes indicators present.
Immediate medical consultation required.
Ongoing management essential.
        """)

        st.markdown("---")
        st.markdown("#### Actual Model Performance")
        perf = pd.DataFrame({
            'Metric': ['Overall Accuracy', 'Weighted F1', 'Pre-D Recall', 'Diabetic Recall'],
            'Value':  ['74.13%', '77.88%', '15.12%', '55.41%'],
        })
        st.dataframe(perf, hide_index=True, use_container_width=True)

        st.markdown("---")
        st.markdown("#### Tech Stack")
        st.code("""
Python 3.9
scikit-learn
imbalanced-learn
pandas / numpy
matplotlib
streamlit
joblib
        """, language="text")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown('<div class="footer">Smart Healthcare Prediction System · CDC BRFSS 2015 · Ensemble Machine Learning</div>', unsafe_allow_html=True)