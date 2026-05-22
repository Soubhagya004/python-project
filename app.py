import streamlit as st
import numpy as np
import pickle

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)


model = pickle.load(open('rf_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))


st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1, h2, h3, h4 {
    color: white;
}

.stButton > button {
    width: 100%;
    background-color: #00ADB5;
    color: white;
    border-radius: 12px;
    height: 3.2em;
    font-size: 18px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #008C94;
    color: white;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

st.title("💳 Credit Card Fraud Detection System")

st.markdown("""
Detect whether a transaction is **Fraudulent** or **Legitimate**
using Machine Learning.
""")

st.markdown("---")


st.subheader("📥 Enter Transaction Details")

features = []

# Two-column layout
col1, col2 = st.columns(2)

# V1 - V14
for i in range(1, 15):
    with col1:
        val = st.number_input(f'V{i}', value=0.0, format="%.4f")
        features.append(val)

# V15 - V28
for i in range(15, 29):
    with col2:
        val = st.number_input(f'V{i}', value=0.0, format="%.4f")
        features.append(val)


st.markdown("### 💰 Transaction Amount")

amount = st.number_input(
    'Enter Transaction Amount',
    min_value=0.0,
    value=0.0,
    format="%.2f"
)


amount_scaled = scaler.transform([[amount]])[0][0]

# Add to features
features.append(amount_scaled)

# Convert to numpy array
features = np.array(features).reshape(1, -1)

st.markdown("---")


if st.button("🔍 Predict Transaction"):

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0][1]

    st.subheader("📊 Prediction Result")

    # Fraud / Legitimate
    if prediction == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")

    # Probability
    st.write(f"### Fraud Probability: {probability * 100:.2f}%")

    # Risk Level
    if probability < 0.30:
        st.info("🟢 Risk Level: LOW")

    elif probability < 0.70:
        st.warning("🟠 Risk Level: MEDIUM")

    else:
        st.error("🔴 Risk Level: HIGH")

    st.markdown("---")

    # Extra Insights
    st.subheader("📌 Transaction Summary")

    st.write(f"💰 Transaction Amount: ₹ {amount:.2f}")
    st.write(f"📈 Fraud Score: {probability:.4f}")

    if prediction == 1:
        st.write("⚠ The transaction shows suspicious behavior patterns.")
    else:
        st.write("✔ The transaction appears normal and safe.")



st.markdown("---")

st.caption("Built using Streamlit + Machine Learning")