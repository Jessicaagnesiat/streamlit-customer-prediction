import streamlit as st
import numpy as np
import pickle

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛒",
    layout="centered"
)

# ===============================
# CUSTOM CSS (Modern Dark Theme)
# ===============================
st.markdown("""
<style>
body {
    background-color: #0E1117;
}

.big-title {
    font-size: 40px;
    font-weight: 700;
    text-align: center;
    color: white;
}

.subtitle {
    text-align: center;
    color: #A0AEC0;
    margin-bottom: 30px;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg,#4F8CFF,#1DA1F2);
    color: white;
    font-weight: bold;
    border-radius: 10px;
    height: 45px;
}

.result-card {
    background-color: #1E222B;
    padding: 25px;
    border-radius: 15px;
    margin-top: 25px;
}

.badge-high {
    background-color: #16a34a;
    padding: 6px 15px;
    border-radius: 20px;
    color: white;
    display: inline-block;
}

.badge-medium {
    background-color: #f59e0b;
    padding: 6px 15px;
    border-radius: 20px;
    color: white;
    display: inline-block;
}

.badge-low {
    background-color: #dc2626;
    padding: 6px 15px;
    border-radius: 20px;
    color: white;
    display: inline-block;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LOAD MODEL
# ===============================
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ===============================
# TITLE
# ===============================
st.markdown('<div class="big-title">Customer Purchase Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict whether a customer will make a future purchase</div>', unsafe_allow_html=True)

# ===============================
# INPUT SECTION
# ===============================
col1, col2 = st.columns(2)

with col1:
    Total_Session = st.number_input("Total Session", min_value=0, value=5)
    Total_Action = st.number_input("Total Action", min_value=0, value=10)
    search = st.number_input("Search Count", min_value=0, value=3)
    add_to_cart = st.number_input("Add to Cart", min_value=0, value=1)

with col2:
    add_to_wishlist = st.number_input("Add to Wishlist", min_value=0, value=1)
    Recency = st.number_input("Recency (days)", min_value=0, value=30)
    Total_Spent = st.number_input("Total Spent", min_value=0.0, value=500.0)
    Avg_Spent_Per_Session = st.number_input("Avg Spent Per Session", min_value=0.0, value=100.0)

# ===============================
# PREDICT BUTTON
# ===============================
if st.button("Predict Purchase Probability"):

    input_data = np.array([[ 
        Total_Session,
        Total_Action,
        search,
        add_to_cart,
        add_to_wishlist,
        Recency,
        Total_Spent,
        Avg_Spent_Per_Session
    ]])

    scaled = scaler.transform(input_data)
    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0][1]

    percentage = round(probability * 100, 2)

    # ===============================
    # RESULT CARD
    # ===============================
    st.markdown('<div class="result-card">', unsafe_allow_html=True)

    st.subheader("Prediction Result")

    # Risk Badge
    if probability >= 0.7:
        st.markdown('<div class="badge-high">High Potential Buyer</div>', unsafe_allow_html=True)
        recommendation = "Send loyalty rewards and personalized promotions."
    elif probability >= 0.4:
        st.markdown('<div class="badge-medium">Medium Potential</div>', unsafe_allow_html=True)
        recommendation = "Use retargeting and limited-time discounts."
    else:
        st.markdown('<div class="badge-low">Low Conversion Risk</div>', unsafe_allow_html=True)
        recommendation = "Apply re-engagement campaigns."

    # Probability Bar
    st.progress(int(percentage))

    st.markdown(f"### {percentage}% Purchase Probability")

    st.markdown(f"**Business Recommendation:** {recommendation}")

    st.markdown('</div>', unsafe_allow_html=True)
