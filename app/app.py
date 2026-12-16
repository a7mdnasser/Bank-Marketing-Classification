
import sys
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.predict import THRESHOLD, load_model, predict

st.set_page_config(
    page_title="BankVision",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

PAGES = ["Overview", "Single Prediction", "Batch Prediction", "Model Insights"]

BLUE, TEAL, CORAL, VIOLET = "#356FE8", "#27B5A5", "#E8677F", "#8D83E8"

# name: (label, min, max, step)
NUMS = {
    "age": ("Age", 18, 95, 1),
    "balance": ("Balance (€)", -8019, 102127, 100),
    "day": ("Day of month", 1, 31, 1),
    "campaign": ("Contacts this campaign", 1, 63, 1),
    "pdays": ("Days since last contact", -1, 871, 1),
    "previous": ("Earlier contacts", 0, 275, 1)
}

YN = ["no", "yes"]

CATS = {
    "job": ("Job", "admin. blue-collar entrepreneur housemaid management retired self-employed services student technician unemployed unknown".split()),
    "marital": ("Marital status", ["married", "single", "divorced"]),
    "education": ("Education", ["primary", "secondary", "tertiary", "unknown"]),
    "default": ("Credit in default", YN),
    "housing": ("Housing loan", YN),
    "loan": ("Personal loan", YN),
    "contact": ("Contact type", ["cellular", "telephone", "unknown"]),
    "month": ("Last contact month", "jan feb mar apr may jun jul aug sep oct nov dec".split()),
    "poutcome": ("Previous outcome", ["unknown", "failure", "other", "success"])
}

GROUPS = {
    "Personal information": ["age", "job", "marital", "education"],
    "Financial information": ["balance", "default", "housing", "loan"],
    "Campaign information": ["day", "month", "contact", "campaign"],
    "Previous contact history": ["pdays", "previous", "poutcome"]
}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #172642;
    background:
        radial-gradient(circle at 5% 35%, #7199ff22, transparent 35%),
        radial-gradient(circle at 95% 45%, #43c8c525, transparent 35%),
        radial-gradient(circle at 50% 100%, #8d83e820, transparent 35%),
        #F3F6FC;
}

header[data-testid="stHeader"] {
    background: #F3F6FC;
}

.block-container {
    max-width: 1440px;
    padding-top: 4.5rem;
}

h1, h2, h3, h4, p, label {
    color: #172642;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.st-key-nav, .glass, [class*="st-key-card"] {
    background: #ffffffb8;
    border: 1px solid #dfe8f6;
    border-radius: 22px;
    box-shadow: 0 10px 30px #4a68a014;
    backdrop-filter: blur(16px);
    padding: 18px;
}

.glass {
    margin-bottom: 14px;
    transition: transform .2s, box-shadow .2s;
}

.glass:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 34px #356fe826;
}

.glass b {
    display: block;
    font-size: 1.8rem;
    letter-spacing: -.03em;
}

.glass span {
    color: #66758f;
    font-size: .86rem;
}

.st-key-nav {
    padding: 10px 14px;
    margin-bottom: 12px;
    align-items: center;
}

.stButton button, .stDownloadButton button {
    border-radius: 12px;
    border: 1px solid #dbe5f6;
    background: #fff;
    color: #35507f;
    transition: all .2s;
}

.stButton button:hover, .stDownloadButton button:hover {
    border-color: #43C8C5;
    box-shadow: 0 0 16px #43c8c577;
    color: #245bc9;
}

.stButton button[kind="primary"] {
    background: linear-gradient(110deg, #356FE8, #35b9c8);
    border: 0;
    box-shadow: 0 0 18px #356fe855;
}

.stButton button[kind="primary"] p {
    color: #fff;
}

[class*="st-key-field"] {
    border: 1px solid transparent;
    border-radius: 16px;
    padding: 8px;
    transition: all .25s;
}

[class*="st-key-field"]:focus-within {
    background: #fff;
    border-color: #8fb0f5;
    box-shadow: 0 0 20px #356fe833;
}

.stNumberInput input {
    text-align: center;
    font-weight: 700;
    background: #fff;
    color: #172642;
}

[data-baseweb="select"] > div {
    background: #fff;
    border-radius: 11px;
    color: #172642;
}

.edited {
    color: #356FE8;
    font-size: .72rem;
    background: #e8f0ff;
    border-radius: 9px;
    padding: 2px 8px;
    margin-left: 6px;
}

.hero {
    padding: 30px;
    background: linear-gradient(115deg, #fff, #e5efff 55%, #e0f8f4);
}

.hero h1 {
    font-size: clamp(1.8rem, 4vw, 2.9rem);
    margin: 0;
    letter-spacing: -.04em;
}

.result {
    text-align: center;
    padding: 26px;
    border-radius: 26px;
    background: #ffffffd9;
    border: 2px solid var(--c);
    box-shadow: 0 0 34px var(--g);
}

.yes {
    --c: #27B5A5;
    --g: #27b5a555;
    animation: inyes .5s;
}

.no {
    --c: #E8677F;
    --g: #e8677f48;
    animation: inno .5s;
}

@keyframes inyes {
    from { opacity: .2; transform: scale(.96); }
}

@keyframes inno {
    from { opacity: .2; transform: scale(.96); }
}

.ring {
    width: 170px;
    height: 170px;
    margin: 12px auto;
    border-radius: 50%;
    display: grid;
    place-items: center;
    background: conic-gradient(var(--c) var(--p), #e8eef8 0);
}

.ring div {
    width: 136px;
    height: 136px;
    border-radius: 50%;
    background: #fff;
    display: grid;
    place-items: center;
    font-size: 1.9rem;
    font-weight: 800;
}

.tbl {
    max-height: 460px;
    overflow: auto;
    border-radius: 16px;
    border: 1px solid #dfe8f6;
    background: #fff;
    margin-bottom: 14px;
}

.tbl table {
    width: 100%;
    border-collapse: collapse;
    font-size: .82rem;
    white-space: nowrap;
}

.tbl th, .tbl td {
    padding: 8px 12px;
    border: 0;
    border-bottom: 1px solid #edf1f8;
    text-align: left;
}

.tbl th {
    position: sticky;
    top: 0;
    background: #edf3ff;
}

.tbl tr:hover td {
    background: #f3f7ff;
}

.tbl td.y {
    background: #dcf7f2;
    color: #08766a;
    font-weight: 700;
}

.tbl td.n {
    background: #fde6ea;
    color: #b52e49;
    font-weight: 700;
}

.tbl td.y:hover, .tbl td.n:hover {
    box-shadow: inset 0 0 0 2px currentColor;
}

@media(prefers-reduced-motion: reduce) {
    * {
        animation: none !important;
        transition: none !important;
    }
}
</style>"""


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def cards(items):
    for col, (value, label) in zip(st.columns(len(items)), items):
        col.markdown(
            f"<div class='glass'><b>{value}</b><span>{label}</span></div>",
            unsafe_allow_html=True
        )


def note(title, text):
    html(f"<div class='glass'><h4>{title}</h4><span>{text}</span></div>")


def show(fig, title, height=330):
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#263957", family="Plus Jakarta Sans")
    )

    st.plotly_chart(
        fig,
        theme=None,
        config={"displayModeBar": False}
    )


@st.cache_resource
def get_model():
    return load_model()


def go_to(page):
    st.session_state.page = page


# ---------- Single prediction ----------

def sync(name):
    value = st.session_state[f"n_{name}"]
    st.session_state[f"v_{name}"] = value


def bump(name, delta):
    _, low, high, _ = NUMS[name]

    current = st.session_state[f"v_{name}"]

    if current is None:
        return

    new_value = max(low, min(high, current + delta))

    st.session_state[f"v_{name}"] = new_value
    st.session_state[f"n_{name}"] = new_value


def numeric(name):
    label, low, high, step = NUMS[name]

    value = st.session_state.setdefault(f"v_{name}", None)
    st.session_state.setdefault(f"n_{name}", None)

    hint = " <small>(-1 = never contacted before)</small>" if name == "pdays" else ""

    with st.container(key=f"field_{name}"):

        html(f"<b>{label}</b>{hint}")

        with st.container(
            horizontal=True,
            vertical_alignment="center",
            wrap=False
        ):

            st.button(
                "−",
                key=f"minus_{name}",
                on_click=bump,
                args=(name, -step),
                disabled=value is None or value <= low
            )

            st.number_input(
                label,
                min_value=low,
                max_value=high,
                value=None,
                step=step,
                key=f"n_{name}",
                placeholder="Enter value...",
                label_visibility="collapsed",
                on_change=sync,
                args=(name,)
            )

            st.button(
                "+",
                key=f"plus_{name}",
                on_click=bump,
                args=(name, step),
                disabled=value is None or value >= high
            )


@st.fragment
def single_page():

    left, right = st.columns([2.1, 1], gap="large")

    with left:

        cols = st.columns(2)

        for i, (group, fields) in enumerate(GROUPS.items()):

            with cols[i % 2], st.container(key=f"card_{i}"):

                st.markdown(f"#### {group}")

                for f in fields:

                    if f in NUMS:
                        numeric(f)

                    else:
                        st.selectbox(
                            CATS[f][0],
                            CATS[f][1],
                            key=f"c_{f}"
                        )

    with right:

        missing = [
            NUMS[f][0]
            for f in NUMS
            if st.session_state.get(f"v_{f}") is None
        ]

        if missing:

            html("""
            <div class='glass' style='text-align:center;padding:30px;'>
                <h3>Ready for prediction?</h3>
                <p>Enter the customer information to get a prediction.</p>
            </div>
            """)

            st.info(
                "Please fill in these numeric fields: "
                + ", ".join(missing)
            )

            return

        try:

            model = get_model()

            row = {
                f: st.session_state[
                    f"v_{f}" if f in NUMS else f"c_{f}"
                ]
                for f in model.feature_names_in_
            }

            out = predict(
                model,
                pd.DataFrame(
                    [row],
                    columns=model.feature_names_in_
                )
            ).iloc[0]

        except Exception as e:

            st.error(f"Prediction unavailable: {e}")
            return

        p = float(out["Subscription Probability"])
        yes = out["Prediction"] == "yes"

        html(f"""
        <div class='result {"yes" if yes else "no"}'>
            <h3>{"Likely to Subscribe" if yes else "Unlikely to Subscribe"}</h3>

            <div class='ring' style='--p:{p:.2%}'>
                <div>{p:.1%}</div>
            </div>

            <p><b>Predicted class: {"YES" if yes else "NO"}</b></p>

            <p>
                The estimated probability is
                {"at or above" if yes else "below"}
                the {THRESHOLD:.0%} decision threshold.
            </p>

            <small>
                A model estimate, not a guarantee.
                It updates as you change inputs.
            </small>
        </div>
        """)


# ---------- Overview ----------

def overview():

    html("""
    <div class='glass hero'>
        <h1>Know whom to call next</h1>
        <p>
            BankVision estimates which customers are likely
            to open a term deposit, using information available
            before the call.
        </p>
    </div>
    """)

    cards([
        ("45,211", "Total customers"),
        ("5,289", "Successful subscriptions"),
        ("11.70%", "Subscription rate"),
        ("88.30%", "Non-subscription rate")
    ])

    a, b = st.columns([1, 1.2])

    with a:

        show(
            go.Figure(
                go.Pie(
                    labels=["Did not subscribe", "Subscribed"],
                    values=[39922, 5289],
                    hole=.68,
                    marker=dict(colors=["#C9D8F5", TEAL]),
                    sort=False
                )
            ),
            "Target distribution"
        )

    with b:

        note(
            "Subscribers are the minority",
            "Only about 1 in 9 customers subscribed, "
            "so accuracy alone is a weak measure of success."
        )

        note(
            "Rate and volume differ",
            "Students convert at the highest rate (28.68%), "
            "while management brings the most subscriptions (1,301)."
        )

        note(
            "The project",
            "An XGBoost model on 15 features. "
            "Call duration is excluded because it is only known after the call."
        )

    for col, page in zip(st.columns(3), PAGES[1:]):

        col.button(
            f"Open {page}",
            on_click=go_to,
            args=(page,),
            width="stretch"
        )


# ---------- Batch prediction ----------

def table(df):

    head = "".join(
        f"<th>{escape(str(c))}</th>"
        for c in df.columns
    )

    body = ""

    for row in df.itertuples(index=False):

        body += "<tr>" + "".join(
            f"<td class='{ {'YES': 'y', 'NO': 'n'}.get(v, '') if c == 'Prediction' else ''}'>{escape(str(v))}</td>"
            for c, v in zip(df.columns, row)
        ) + "</tr>"

    html(
        f"<div class='tbl'><table><tr>{head}</tr>{body}</table></div>"
    )


def prepare(raw, model):
    """Validate an upload and return the model's columns in their trained order."""

    data = raw.copy()

    data.columns = data.columns.str.strip().str.lower()

    cols = list(model.feature_names_in_)

    if data.empty:
        raise ValueError("The file has no data rows.")

    if data.columns.duplicated().any():
        raise ValueError("Column names must be unique.")

    missing = [c for c in cols if c not in data]

    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    data = data[cols]

    for c in NUMS:

        try:
            data[c] = pd.to_numeric(data[c])

        except (ValueError, TypeError):
            raise ValueError(
                f"Column '{c}' contains non-numeric values."
            )

    for c in CATS:

        data[c] = (
            data[c].str.strip().str.lower()
            if data[c].dtype != "float64"
            else data[c]
        )

    return data


def batch():

    st.title("Batch prediction")

    file = st.file_uploader(
        "Drop a customer CSV here (comma or semicolon separated)",
        type="csv"
    )

    if file is None:

        note(
            "No file yet",
            "Required columns: " + ", ".join([*NUMS, *CATS]) +
            ". The columns y and duration are optional and ignored."
        )

        return

    try:

        model = get_model()

        raw = pd.read_csv(
            file,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )

        data = prepare(raw, model)

        with st.spinner("Scoring customers"):
            out = predict(model, data)

    except Exception as e:

        st.error(f"Could not score this file. {e}")
        return

    extra = [
        c for c in raw.columns
        if c.strip().lower() not in data.columns
    ]

    if extra:
        st.info("Not used by the model: " + ", ".join(extra))

    unknown = [
        c for c, (_, opts) in CATS.items()
        if not data[c].isin(opts).all()
    ]

    if unknown or data.isna().any().any():

        st.warning(
            "Some values are blank or unrecognised, "
            "so treat those rows with caution. " +
            ", ".join(unknown)
        )

    result = data.reset_index(drop=True)

    result.insert(
        0,
        "Prediction",
        out["Prediction"].str.upper()
    )

    result.insert(
        1,
        "Probability",
        out["Subscription Probability"].map("{:.2%}".format)
    )

    n = int((result["Prediction"] == "YES").sum())

    cards([
        (f"{len(result):,}", "Customers scored"),
        (f"{n:,}", "Predicted YES"),
        (f"{len(result) - n:,}", "Predicted NO"),
        (f"{out['Subscription Probability'].mean():.1%}", "Average probability")
    ])

    table(result.head(200))

    if len(result) > 200:
        st.caption(
            "Showing the first 200 rows. The download has every row."
        )

    st.download_button(
        "Download results CSV",
        result.to_csv(index=False),
        "bankvision_predictions.csv",
        "text/csv"
    )


# ---------- Model insights ----------

def performance():

    st.title("Model insights")

    st.caption(
        "XGBoost, evaluated on the held-out test set of 9,043 customers."
    )

    cards([
        ("87.80%", "Accuracy"),
        ("48.07%", "Precision"),
        ("52.93%", "Recall")
    ])

    cards([
        ("50.38%", "F1-score"),
        ("80.65%", "ROC-AUC"),
        ("46.70%", "PR-AUC")
    ])

    a, b = st.columns([1.1, 1])

    with a:

        fig = go.Figure(
            go.Heatmap(
                z=[[7380, 605], [498, 560]],
                x=["Predicted no", "Predicted yes"],
                y=["Actual no", "Actual yes"],
                texttemplate="%{z:,}",
                showscale=False,
                colorscale=[
                    [0, "#E8F2FF"],
                    [1, "#4A86EA"]
                ],
                xgap=5,
                ygap=5
            )
        )

        fig.update_yaxes(autorange="reversed")

        show(fig, "Confusion matrix", 390)

    with b:

        note(
            f"Threshold: {THRESHOLD:.2f}",
            "A probability of 20% or more counts as YES. "
            "It was chosen by F1-score on out-of-fold training predictions."
        )

        note(
            "Precision and recall",
            "About 48 of 100 flagged customers subscribed, "
            "and about 53 of 100 actual subscribers were found "
            "(560 found, 498 missed). "
            "A lower threshold usually raises recall and lowers precision."
        )

        note(
            "ROC-AUC and PR-AUC",
            "ROC-AUC (80.65%) measures how well subscribers rank above others. "
            "PR-AUC (46.70%) focuses on the rare YES class; "
            "compare it with a baseline near 11.70%."
        )

        note(
            "Accuracy in context",
            "Always predicting NO would score about 88.30% accuracy "
            "while finding no subscribers."
        )


# ---------- App navigation ----------

html(CSS)

st.session_state.setdefault("page", PAGES[0])

for f, (_, opts) in CATS.items():

    st.session_state[f"c_{f}"] = st.session_state.get(
        f"c_{f}",
        opts[0]
    )


with st.container(key="nav", horizontal=True):

    st.markdown("**🏦 BankVision**", width="content")

    st.space("stretch")

    for name in PAGES:

        st.button(
            name,
            key=f"nav_{name}",
            on_click=go_to,
            args=(name,),
            type=(
                "primary"
                if st.session_state.page == name
                else "secondary"
            )
        )


pages = {
    "Overview": overview,
    "Single Prediction": single_page,
    "Batch Prediction": batch,
    "Model Insights": performance
}

pages[st.session_state.page]()
