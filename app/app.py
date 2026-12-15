
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# 1. PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import load_model, predict, THRESHOLD

st.set_page_config(
    page_title="BankVision | Marketing Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

FEATURE_COLUMNS = [
    "age", "job", "marital", "education", "default",
    "balance", "housing", "loan", "contact", "month",
    "day", "campaign", "pdays", "previous", "poutcome"
]

# --------------------------------------------------
# 2. DESIGN SYSTEM
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
:root{--bg:#070B14;--panel:#101827;--panel2:#151F31;--line:#26354A;--text:#F4F7FB;--muted:#93A4B8;--mint:#36E0C0;--blue:#60A5FA;--red:#FB7185;--gold:#FBBF24}
html,body,[class*="css"]{font-family:'Inter',sans-serif}
.stApp{background:radial-gradient(ellipse at 78% 0%,rgba(24,111,115,.18),transparent 32%),radial-gradient(ellipse at 0% 35%,rgba(47,94,150,.13),transparent 30%),var(--bg);color:var(--text)}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.3rem;padding-bottom:3rem;max-width:1480px}
h1,h2,h3,h4,p,label{color:var(--text)}
p,.stCaption{color:var(--muted)}
/* Hover-to-reveal navigation rail */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0D1727,#0A111E);border-right:1px solid #26364C;min-width:17rem!important;max-width:17rem!important;transform:translateX(calc(-100% + 13px));transition:transform .28s ease,box-shadow .28s ease;z-index:9999;position:fixed;left:0;top:0;height:100vh;}
[data-testid="stSidebar"]:hover{transform:translateX(0);box-shadow:18px 0 55px rgba(0,0,0,.42)}
[data-testid="stSidebar"]:before{content:'☰';position:absolute;right:0;top:48%;transform:translateX(100%);width:28px;height:54px;display:flex;align-items:center;justify-content:center;background:#12263A;color:var(--mint);border:1px solid #31536A;border-left:0;border-radius:0 10px 10px 0;font-size:15px;box-shadow:8px 5px 20px #0005}
[data-testid="stSidebar"]>div{padding-top:2rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:10px 12px;border-radius:10px;transition:.18s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#1B3044;color:var(--mint)}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,#153E43,#172A3B);border:1px solid #28645F}
.hero{position:relative;overflow:hidden;border:1px solid #28566A;border-radius:25px;padding:38px 40px;margin:4px 0 30px;background:linear-gradient(110deg,rgba(12,29,48,.98),rgba(13,46,57,.93)),radial-gradient(circle at 85% 50%,#1A7B78,transparent 38%);box-shadow:0 18px 55px rgba(0,0,0,.22)}
.hero:after{content:'BV';position:absolute;right:5%;top:50%;transform:translateY(-55%);font-size:clamp(100px,17vw,220px);font-weight:900;letter-spacing:-18px;color:rgba(111,245,220,.055);pointer-events:none}
.hero-kicker{color:var(--mint);font-size:11px;font-weight:800;letter-spacing:2.5px;text-transform:uppercase}
.hero-title{color:#fff;font-size:clamp(29px,3.2vw,43px);font-weight:900;letter-spacing:-1.5px;margin:13px 0 9px;line-height:1.12}
.hero-description{color:#B6C8D9;font-size:14px;max-width:700px;line-height:1.85}
.hero-tag{display:inline-flex;align-items:center;gap:8px;margin-top:20px;padding:8px 13px;border-radius:30px;background:#123C40;border:1px solid #286B68;color:var(--mint);font-size:11px;font-weight:800}
.section-title{font-size:19px;font-weight:800;color:#F4F7FB;margin:28px 0 8px;letter-spacing:-.3px}
.section-subtitle{font-size:12px;color:var(--muted);margin:0 0 17px}
.kpi-card,.info-card{background:linear-gradient(145deg,rgba(22,35,54,.96),rgba(13,22,36,.96));border:1px solid var(--line);border-radius:18px;padding:21px;min-height:130px;box-shadow:0 9px 28px rgba(0,0,0,.13);transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease}
.kpi-card:hover,.info-card:hover{transform:translateY(-4px);border-color:#3D817E;box-shadow:0 16px 34px rgba(0,0,0,.25)}
.kpi-label,.info-label{color:#9EADC0;font-size:11px;font-weight:700;letter-spacing:1px}
.kpi-value,.info-value{color:#fff;font-size:29px;font-weight:900;margin-top:12px;letter-spacing:-.7px}
.kpi-note{color:var(--mint);font-size:11px;margin-top:5px}
.info-value{font-size:23px}
.result-card{background:linear-gradient(120deg,#103B3A,#102A37 75%);border:1px solid #287F73;border-radius:22px;padding:28px;margin-top:22px;box-shadow:0 18px 45px rgba(13,180,151,.10);position:relative;overflow:hidden}
.result-card:after{content:'✓';position:absolute;right:28px;top:8px;font-size:100px;font-weight:900;color:#B7FFF0;opacity:.055}
.result-card-negative{background:linear-gradient(120deg,#3A1D2A,#202236 78%);border-color:#81475C;box-shadow:0 18px 45px rgba(251,113,133,.08)}
.result-card-negative:after{content:'×';color:#FFD1D9}
.result-label{color:#A9C8C9;font-size:11px;font-weight:800;letter-spacing:1.5px}
.result-value{color:#fff;font-size:clamp(28px,3vw,38px);font-weight:900;margin:10px 0}
.result-probability{color:var(--mint);font-size:25px;font-weight:900}
.result-card-negative .result-probability{color:#FF91A4}
div.stButton>button,div[data-testid="stFormSubmitButton"]>button{background:linear-gradient(100deg,#20BFA8,#48E5C8);color:#06171A;border:0;border-radius:12px;padding:11px 22px;font-weight:900;min-height:46px;transition:all .2s ease;box-shadow:0 8px 22px rgba(32,227,194,.14)}
div.stButton>button:hover,div[data-testid="stFormSubmitButton"]>button:hover{background:#72F5DC;color:#06171A;transform:translateY(-2px);box-shadow:0 12px 28px rgba(32,227,194,.23)}
div[data-testid="stForm"]{background:rgba(16,24,39,.88);border:1px solid var(--line);border-radius:20px;padding:24px}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]>div{background:#17243A;color:white;border-color:#334762;border-radius:10px}
.stFileUploader{background:rgba(16,24,39,.8);border:1px dashed #3B6680;border-radius:17px;padding:15px}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#17243A,#101A2B);border:1px solid var(--line);border-radius:15px;padding:17px}
div[data-testid="stMetricLabel"]{color:var(--muted)}
div[data-testid="stMetricValue"]{color:#fff}
[data-testid="stDataFrame"]{border:1px solid #2A3B52;border-radius:14px;overflow:hidden}
[data-testid="stDataFrame"] [role="gridcell"]{transition:background-color .16s ease,color .16s ease}
[data-testid="stDataFrame"] [role="gridcell"]:hover{background:#24445A!important;color:#fff!important}
hr{border-color:var(--line)}
footer{visibility:hidden}
@media(max-width:700px){.hero{padding:27px 23px}.hero:after{right:2%;font-size:100px}.block-container{padding-left:1rem;padding-right:1rem}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="padding: 0 8px 25px 8px;">
        <div style="font-size: 27px;">🏦</div>
        <div style="font-size: 21px; font-weight: 800; color: white;">
            Bank<span style="color:#20E3C2;">Vision</span>
        </div>
        <div style="font-size: 10px; color:#91A1B8; letter-spacing:1.5px;">
            MARKETING INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")

    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Single Prediction",
            "Batch Prediction",
            "Model Insights"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("#### MODEL STATUS")
    st.markdown(
        "<span style='color:#20E3C2;'>●</span> "
        "<span style='color:#C4D2E2;'>Model loaded successfully</span>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="margin-top:18px; font-size:12px; color:#91A1B8;">
            <div>Algorithm</div>
            <div style="color:white; font-weight:700; margin:5px 0 12px 0;">
                XGBoost Classifier
            </div>
            <div>Decision Threshold</div>
            <div style="color:#20E3C2; font-weight:700; margin-top:5px;">
                {THRESHOLD:.2f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("BankVision • ML Classification Project")


# --------------------------------------------------
# 5. REUSABLE COMPONENTS
# --------------------------------------------------

def hero(title, description, kicker="BANK MARKETING ANALYTICS"):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-kicker">{kicker}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-description">{description}</div>
        <div class="hero-tag">● XGBoost Prediction Engine</div>
    </div>
    """, unsafe_allow_html=True)


def kpi_card(label, value, note):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(
            f'<div class="section-subtitle">{subtitle}</div>',
            unsafe_allow_html=True
        )


def style_prediction_table(dataframe):
    """Color the Prediction cells and add a subtle hover treatment."""
    def color_prediction(value):
        if value == "yes":
            return "background-color: #123F38; color: #65F0C7; font-weight: 800; border-radius: 6px;"
        if value == "no":
            return "background-color: #452532; color: #FF9AAA; font-weight: 800; border-radius: 6px;"
        return ""

    return dataframe.style.map(color_prediction, subset=["Prediction"]).format(
        {"Subscription Probability": "{:.1%}"}
    )


# --------------------------------------------------
# 6. OVERVIEW
# --------------------------------------------------

if page == "Overview":

    hero(
        "Smarter Campaign Decisions.",
        "Predict customer subscription behavior using machine learning. "
        "Identify promising customers and support more informed marketing decisions."
    )

    section("Model Performance", "Final evaluation results on the held-out test set.")

    metrics = [
        ("ACCURACY", "87.80%", "Overall correct predictions"),
        ("PRECISION", "48.07%", "Positive prediction reliability"),
        ("RECALL", "52.93%", "Actual subscribers identified"),
        ("F1 SCORE", "50.38%", "Precision and recall balance"),
        ("ROC-AUC", "80.65%", "Class separation"),
        ("PR-AUC", "46.70%", "Positive-class performance")
    ]

    cols = st.columns(3)
    for index, (label, value, note) in enumerate(metrics):
        with cols[index % 3]:
            kpi_card(label, value, note)

    section("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">DATASET SIZE</div>
            <div class="info-value">45,211</div>
            <div class="info-label">Customer records</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">INPUT FEATURES</div>
            <div class="info-value">15</div>
            <div class="info-label">Customer and campaign attributes</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">POSITIVE CLASS</div>
            <div class="info-value">11.70%</div>
            <div class="info-label">Customers who subscribed</div>
        </div>
        """, unsafe_allow_html=True)

    section("How It Works")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("""
        <div class="info-card">
            <div style="color:#20E3C2;font-size:22px;font-weight:800;">01</div>
            <h4>Customer Data</h4>
            <p>Enter customer attributes or upload a CSV file.</p>
        </div>
        """, unsafe_allow_html=True)

    with step2:
        st.markdown("""
        <div class="info-card">
            <div style="color:#48BDF5;font-size:22px;font-weight:800;">02</div>
            <h4>ML Prediction</h4>
            <p>The trained pipeline processes the data and estimates subscription probability.</p>
        </div>
        """, unsafe_allow_html=True)

    with step3:
        st.markdown("""
        <div class="info-card">
            <div style="color:#FFB84D;font-size:22px;font-weight:800;">03</div>
            <h4>Decision Support</h4>
            <p>Review predicted outcomes to support campaign prioritization.</p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# 7. SINGLE PREDICTION
# --------------------------------------------------

elif page == "Single Prediction":

    hero(
        "Customer Prediction",
        "Enter customer information to estimate the likelihood of subscribing to a term deposit.",
        "SINGLE CUSTOMER ANALYSIS"
    )

    with st.form("prediction_form"):

        section("Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)

        with col2:
            job = st.selectbox(
                "Job",
                [
                    "admin.", "blue-collar", "entrepreneur", "housemaid",
                    "management", "retired", "self-employed", "services",
                    "student", "technician", "unemployed", "unknown"
                ]
            )

        with col3:
            marital = st.selectbox("Marital Status", ["married", "single", "divorced"])

        col1, col2, col3 = st.columns(3)

        with col1:
            education = st.selectbox(
                "Education",
                ["primary", "secondary", "tertiary", "unknown"]
            )

        with col2:
            default = st.selectbox("Credit in Default", ["no", "yes"])

        with col3:
            balance = st.number_input("Account Balance", value=1000)

        section("Financial Information")

        col1, col2 = st.columns(2)

        with col1:
            housing = st.selectbox("Housing Loan", ["no", "yes"])

        with col2:
            loan = st.selectbox("Personal Loan", ["no", "yes"])

        section("Campaign Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            contact = st.selectbox("Contact Type", ["cellular", "telephone", "unknown"])

        with col2:
            month = st.selectbox(
                "Last Contact Month",
                ["jan", "feb", "mar", "apr", "may", "jun",
                 "jul", "aug", "sep", "oct", "nov", "dec"]
            )

        with col3:
            day = st.number_input("Day of Month", min_value=1, max_value=31, value=15)

        col1, col2, col3 = st.columns(3)

        with col1:
            campaign = st.number_input("Contacts During Campaign", min_value=1, value=1)

        with col2:
            pdays = st.number_input("Days Since Previous Contact (-1 = Never)", min_value=-1, value=-1)

        with col3:
            previous = st.number_input("Previous Contacts", min_value=0, value=0)

        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            ["unknown", "failure", "other", "success"]
        )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        customer_data = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "month": month,
            "day": day,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome
        }], columns=FEATURE_COLUMNS)

        try:
            result = predict(model, customer_data)

            prediction = result["Prediction"].iloc[0]
            probability = result["Subscription Probability"].iloc[0]

            card_class = "" if prediction == "yes" else "result-card-negative"

            result_title = (
                "Likely to Subscribe"
                if prediction == "yes"
                else "Unlikely to Subscribe"
            )

            st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-label">PREDICTION RESULT</div>
                <div class="result-value">{result_title}</div>
                <div class="result-probability">{probability:.1%}</div>
                <div style="color:#B7C9D9;font-size:13px;">
                    Estimated subscription probability
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(float(probability))

            st.caption(
                f"Decision threshold: {THRESHOLD:.2f}. "
                "This is a model estimate, not a guarantee of customer behavior."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# 8. BATCH PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    hero(
        "Batch Prediction",
        "Analyze multiple customer records in one operation. "
        "Upload a CSV file and generate predictions for all valid records.",
        "BULK CUSTOMER ANALYSIS"
    )

    section("Upload Customer Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="The CSV must contain the 15 model input features."
    )

    if uploaded_file is not None:

        try:
            file_signature = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get("batch_file_signature") != file_signature:
                st.session_state.pop("batch_results", None)
                st.session_state["batch_file_signature"] = file_signature

            raw_batch_data = pd.read_csv(uploaded_file)

            batch_data = raw_batch_data.drop(
                columns=["y", "duration"],
                errors="ignore"
            )

            missing_columns = [
                col for col in FEATURE_COLUMNS
                if col not in batch_data.columns
            ]

            if missing_columns:
                st.error(
                    "Missing required columns: " + ", ".join(missing_columns)
                )

            else:
                batch_data = batch_data[FEATURE_COLUMNS]

                st.success(f"{len(batch_data):,} customer records loaded.")

                st.dataframe(
                    raw_batch_data.head(5),
                    use_container_width=True
                )

                if st.button("Generate Batch Predictions", use_container_width=True):

                    with st.spinner("Analyzing customer records..."):

                        probabilities = model.predict_proba(batch_data)[:, 1]
                        predictions = (probabilities >= THRESHOLD).astype(int)

                        output = raw_batch_data.copy()
                        output["Subscription Probability"] = probabilities
                        output["Prediction"] = pd.Series(
                            predictions,
                            index=output.index
                        ).map({0: "no", 1: "yes"})

                        st.session_state["batch_results"] = output

                if "batch_results" in st.session_state:

                    output = st.session_state["batch_results"]

                    yes_count = (output["Prediction"] == "yes").sum()
                    no_count = (output["Prediction"] == "no").sum()

                    section("Prediction Summary")

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Customers", f"{len(output):,}")
                    c2.metric("Predicted Subscribers", f"{yes_count:,}")
                    c3.metric("Predicted Non-Subscribers", f"{no_count:,}")

                    st.markdown(
                        "<span style='color:#65F0C7;font-weight:800;'>● YES</span> &nbsp; "
                        "<span style='color:#FF9AAA;font-weight:800;'>● NO</span> "
                        "<span style='color:#91A1B8;font-size:11px;'>— hover over a result cell for emphasis</span>",
                        unsafe_allow_html=True
                    )
                    st.dataframe(
                        style_prediction_table(output),
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = output.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="bank_marketing_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:
            st.error(f"Unable to process the uploaded file: {error}")


# --------------------------------------------------
# 9. MODEL INSIGHTS
# --------------------------------------------------

elif page == "Model Insights":

    hero(
        "Model Performance & Insights",
        "Explore the final model evaluation, classification behavior, "
        "and the decision threshold used by the prediction engine.",
        "MODEL EVALUATION"
    )

    section("Final Test Metrics")

    metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        "Score": [0.8780, 0.4807, 0.5293, 0.5038, 0.8065, 0.4670]
    })

    fig = px.bar(
        metrics,
        x="Metric",
        y="Score",
        text=metrics["Score"].apply(lambda x: f"{x:.1%}"),
        color="Score",
        color_continuous_scale=["#24516B", "#20E3C2"]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080E1B",
        plot_bgcolor="#111B2E",
        font_color="#E8F0F8",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        coloraxis_showscale=False,
        margin=dict(l=20, r=20, t=25, b=20),
        height=360
    )

    st.plotly_chart(fig, use_container_width=True)

    section("Confusion Matrix", "Final predictions on the held-out test set.")

    confusion_matrix = [[7380, 605], [498, 560]]

    matrix_fig = go.Figure(
        data=go.Heatmap(
            z=confusion_matrix,
            x=["Predicted No", "Predicted Yes"],
            y=["Actual No", "Actual Yes"],
            text=[
                ["TN<br>7,380", "FP<br>605"],
                ["FN<br>498", "TP<br>560"]
            ],
            texttemplate="%{text}",
            colorscale=[
                [0, "#142B40"],
                [0.5, "#176B70"],
                [1, "#20E3C2"]
            ],
            showscale=False
        )
    )

    matrix_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080E1B",
        plot_bgcolor="#111B2E",
        font_color="#FFFFFF",
        height=350,
        margin=dict(l=20, r=20, t=25, b=20)
    )

    st.plotly_chart(matrix_fig, use_container_width=True)

    section("Model Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">ALGORITHM</div>
            <div class="info-value">XGBoost</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">DECISION THRESHOLD</div>
            <div class="info-value">{THRESHOLD:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">EVALUATION SET</div>
            <div class="info-value">Test Set</div>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "The threshold was selected using out-of-fold predictions on the "
        "training data. The test set was reserved for final evaluation."
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:10px 0 0 0;">
    <div style="color:#20E3C2;font-weight:800;font-size:14px;">
        BANKVISION
    </div>
    <div style="color:#71839B;font-size:11px;margin-top:6px;">
        Bank Marketing Campaign Success Prediction • Machine Learning Project
    </div>
</div>
""", unsafe_allow_html=True)
