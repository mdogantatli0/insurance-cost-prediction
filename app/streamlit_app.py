"""Interactive demo:  streamlit run app/streamlit_app.py"""
import pandas as pd
import streamlit as st

from insurance_cost.predict import load_model, predict_with_interval

st.set_page_config(page_title="Insurance Cost Estimator", page_icon="🩺", layout="centered")


@st.cache_resource
def _model():
    return load_model()


st.title("🩺 Medical Insurance Cost Estimator")
st.caption("Educational demo trained on the Medical Cost Personal Dataset (simulated US data). "
           "Not a real quote and not financial or medical advice.")

with st.sidebar:
    st.header("Person")
    age = st.slider("Age", 18, 64, 35)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    bmi = st.slider("BMI", 15.0, 50.0, 28.0, 0.1)
    children = st.slider("Children", 0, 5, 1)
    smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

model = _model()
point, lo, hi = predict_with_interval(age, sex, bmi, children, smoker, region, model=model)

c1, c2, c3 = st.columns(3)
c1.metric("Estimated annual charges", f"${point:,.0f}")
c2.metric("90% interval - low", f"${lo:,.0f}")
c3.metric("90% interval - high", f"${hi:,.0f}")
st.info("The interval comes from out-of-fold training residuals: about 9 in 10 similar people "
        "are expected to fall inside it. It is wide because some people have costs "
        "that none of the six inputs can explain.")

st.subheader("What-if: effect of BMI")
grid = [round(b, 1) for b in pd.Series(range(160, 501, 5)) / 10]
curve = pd.DataFrame({
    "BMI": grid,
    "Non-smoker": [predict_with_interval(age, sex, b, children, "no", region, model=model)[0] for b in grid],
    "Smoker": [predict_with_interval(age, sex, b, children, "yes", region, model=model)[0] for b in grid],
}).set_index("BMI")
st.line_chart(curve)
st.caption("Note the jump for smokers at BMI 30: the model uses an obesity x smoking interaction.")
