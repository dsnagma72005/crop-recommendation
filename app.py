
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
import plotly.express as px

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="AgroSmart | Crop Recommendation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------- Dark Green Modern Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #061a12, #0b2419, #102e20);
    color: #ecfdf5;
}

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stSidebar"] {
    display: none;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #064e3b, #047857, #10b981);
    padding: 2.5rem;
    border-radius: 25px;
    color: white;
    box-shadow: 0 14px 34px rgba(16,185,129,.25);
    margin-bottom: 2rem;
}

.hero h1 {
    color: white;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0;
}

.hero p {
    color: #d1fae5;
    font-size: 1.05rem;
}

/* Result Card */
.result-card {
    background: linear-gradient(135deg, #064e3b, #065f46, #14532d);
    border: 2px solid #10b981;
    border-radius: 25px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    box-shadow: 0 12px 35px rgba(16,185,129,.22);
}

.result-card .emoji {
    font-size: 4.5rem;
    margin-bottom: 10px;
}

.result-card .crop {
    font-size: 2.5rem;
    font-weight: 700;
    color: #6ee7b7;
    letter-spacing: 2px;
}

.result-card .conf {
    font-size: 1.1rem;
    color: #d9f99d;
    margin-top: 10px;
}

.result-card .tag {
    display: inline-block;
    background: rgba(16,185,129,.2);
    color: #a7f3d0;
    padding: 7px 18px;
    border-radius: 30px;
    margin-top: 15px;
    font-size: .9rem;
}

/* Input Cards */
.input-card {
    background: #102e20;
    border: 1px solid #166534;
    border-radius: 16px;
    padding: 12px;
    text-align: center;
    margin-bottom: 5px;
}

.input-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #6ee7b7;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #102e20;
    padding: 15px;
    border-radius: 15px;
    border-left: 5px solid #10b981;
}

div[data-testid="stMetric"] label {
    color: #a7f3d0 !important;
}

div[data-testid="stMetricValue"] {
    color: #6ee7b7 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #047857, #10b981);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    transition: .2s;
    min-height: 42px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #059669, #34d399);
    transform: translateY(-2px);
    color: white;
    box-shadow: 0 5px 15px rgba(16,185,129,.3);
}

/* Increment Decrement Buttons */
div[data-testid="stHorizontalBlock"] .stButton > button {
    font-size: 1.2rem;
}

/* Chart and tables */
.stDataFrame {
    border: 1px solid #166534;
    border-radius: 12px;
}

/* Footer */
.footer {
    text-align: center;
    color: #86a994;
    padding: 2rem 0;
    font-size: .9rem;
}

</style>
""", unsafe_allow_html=True)


# ---------- Load Model ----------
@st.cache_resource
def load_trained_model():

    model_path = Path(__file__).parent / "trained_model.sav"

    if not model_path.exists():
        return None

    try:
        with open(model_path, "rb") as file:
            return pickle.load(file)

    except Exception as e:
        st.error(f"Model Loading Error: {e}")
        return None


load_model = load_trained_model()


# ---------- Crop Emojis ----------
CROP_EMOJI = {
    "rice": "🌾",
    "maize": "🌽",
    "chickpea": "🫘",
    "kidneybeans": "🫘",
    "pigeonpeas": "🫛",
    "mothbeans": "🫘",
    "mungbean": "🫛",
    "blackgram": "🫘",
    "lentil": "🫘",
    "pomegranate": "🍎",
    "banana": "🍌",
    "mango": "🥭",
    "grapes": "🍇",
    "watermelon": "🍉",
    "muskmelon": "🍈",
    "apple": "🍏",
    "orange": "🍊",
    "papaya": "🍈",
    "coconut": "🥥",
    "cotton": "☁️",
    "jute": "🌿",
    "coffee": "☕"
}


# ---------- Session State ----------
defaults = {
    "N": 90,
    "P": 42,
    "K": 43,
    "ph": 6.5,
    "temperature": 25.0,
    "humidity": 80.0,
    "rainfall": 200.0,
    "run_prediction": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------- Increment / Decrement Function ----------
def adjust_value(key, amount, minimum, maximum):
    new_value = st.session_state[key] + amount
    st.session_state[key] = max(
        minimum,
        min(maximum, round(new_value, 2))
    )


# ---------- Input Control ----------
def input_control(label, key, minimum, maximum, step, unit=""):

    st.markdown(f"**{label}**")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:
        st.button(
            "−",
            key=f"{key}_minus",
            use_container_width=True,
            on_click=adjust_value,
            args=(key, -step, minimum, maximum)
        )

    with col2:
        value = st.session_state[key]

        st.markdown(
            f"""
            <div class="input-card">
                <div class="input-value">
                    {value:g} {unit}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.button(
            "+",
            key=f"{key}_plus",
            use_container_width=True,
            on_click=adjust_value,
            args=(key, step, minimum, maximum)
        )


# ---------- Hero Section ----------
st.markdown("""
<div class="hero">
    <h1> AgroSmart Crop Advisor</h1>
    <p>
        AI-powered crop recommendations from your soil
        and weather conditions.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------- Input Section ----------

st.markdown("### Soil Nutrients")

col1, col2 = st.columns(2, gap="large")

with col1:
    input_control("Nitrogen (N)", "N", 0, 200, 1)
    input_control("Phosphorus (P)", "P", 0, 200, 1)

with col2:
    input_control("Potassium (K)", "K", 0, 250, 1)
    input_control("Soil pH", "ph", 0, 14, 0.1)

st.markdown("---")
st.markdown("###  Weather Conditions")

col3, col4, col5 = st.columns(3, gap="large")

with col3:
    input_control(
        "Temperature", "temperature",
        0, 60, 0.5, "°C"
    )

with col4:
    input_control(
        "Humidity", "humidity",
        0, 100, 1, "%"
    )

with col5:
    input_control(
        "Rainfall", "rainfall",
        0, 500, 1, "mm"
    )


# ---------- Recommend Button ----------
st.write("")

col_left, col_center, col_right = st.columns([1, 2, 1])

with col_center:
    if st.button(
        " Recommend Crop",
        use_container_width=True
    ):
        st.session_state.run_prediction = True


# ---------- Input Data ----------
input_data = pd.DataFrame([{
    "N": st.session_state.N,
    "P": st.session_state.P,
    "K": st.session_state.K,
    "temperature": st.session_state.temperature,
    "humidity": st.session_state.humidity,
    "ph": st.session_state.ph,
    "rainfall": st.session_state.rainfall
}])

# ---------- Prediction ----------
if st.session_state.run_prediction:

    if load_model is None:

        st.error("Model file not found or could not be loaded.")

    else:

        try:
            with st.spinner(" Analyzing soil and climate..."):

                crop = str(load_model.predict(input_data)[0])

                probs = load_model.predict_proba(input_data)[0]

            results = (
                pd.DataFrame({
                    "Crop": load_model.classes_,
                    "Score": probs * 100
                })
                .sort_values(
                    "Score",
                    ascending=False
                )
                .head(5)
                .reset_index(drop=True)
            )

            top_score = results.loc[0, "Score"]

            emoji = CROP_EMOJI.get(
                crop.lower(),
                "🌱"
            )

            # ---------- Modern Result Section ----------
            st.markdown("---")
            st.subheader(" Your Crop Recommendation")

            left, right = st.columns([1, 1.4], gap="large")

            with left:
                result_html = f"""
                    <div class="result-card">
                        <div class="emoji">{emoji}</div>
                        <div class="crop">{crop.upper()}</div>
                        <div class="conf">
                            Recommended Crop<br>
                            Confidence: <b>{top_score:.1f}%</b>
                        </div>
                        <div class="tag">
                            ✓ AI Prediction Successful
                        </div>
                    </div>
                    """

                st.markdown(result_html, unsafe_allow_html=True)

                st.progress(
                    min(int(top_score), 100),
                    text=f"Confidence: {top_score:.1f}%"
                            )
            with right:

                st.markdown("### Top 5 Crop Predictions")

                chart_data = results.sort_values("Score")

                fig = px.bar(
                    chart_data,
                    x="Score",
                    y="Crop",
                    orientation="h",
                    text=chart_data["Score"].map(
                        lambda v: f"{v:.1f}%"
                    ),
                    color="Score",
                    color_continuous_scale=[
                        "#064e3b",
                        "#10b981",
                        "#a3e635"
                    ]
                )

                fig.update_layout(
                    height=350,
                    margin=dict(l=10, r=20, t=20, b=10),
                    coloraxis_showscale=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#ecfdf5",
                    xaxis_title="Confidence Score (%)",
                    yaxis_title=""
                )

                fig.update_traces(
                    textposition="outside"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # ---------- Score Table ----------
            st.markdown("---")
            st.subheader(" Prediction Analysis")

            st.dataframe(
                results.style.format({
                    "Score": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Prediction scores indicate the model's relative "
                "confidence and do not guarantee crop suitability or yield."
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")


# ---------- Footer ----------
st.markdown("""
<div class="footer">
     AgroSmart | Built with Python · Streamlit · Machine Learning
</div>
""", unsafe_allow_html=True)
