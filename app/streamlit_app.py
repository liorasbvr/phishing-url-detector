import streamlit as st
import joblib
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.features import extract_features, features_to_ordered_list

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(BASE_DIR, "models", "phishing_model.joblib"))
    columns = joblib.load(os.path.join(BASE_DIR, "models", "feature_columns.joblib"))
    return model, columns

model, columns = load_model()

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️")
st.title("🛡️ Phishing URL Detector")
st.caption(
    "Random Forest classifier trained on 88,647 labeled URLs "
    "(98 offline-computable lexical/URL-structure features). "
    "Test-set accuracy: 93.2% | Precision: 87.6% | Recall: 93.7%"
)

url_input = st.text_input("Enter a URL to check:", placeholder="e.g. https://example.com/login")

if st.button("Analyze URL") and url_input:
    features = extract_features(url_input)
    row = features_to_ordered_list(features, columns)
    X = pd.DataFrame([row], columns=columns)

    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][prediction])

    if prediction == 1:
        st.error(f"⚠️ Likely PHISHING — {probability:.1%} confidence")
    else:
        st.success(f"✅ Likely legitimate — {probability:.1%} confidence")

    with st.expander("See extracted features"):
        st.dataframe(pd.DataFrame(row, index=columns, columns=["value"]))

st.divider()
st.caption(
    "⚠️ Known limitation: network-dependent signals (DNS records, TLS certificate "
    "validity, domain age, Google indexing) are excluded from this model so it can "
    "run fully offline — a production version would incorporate live lookups for "
    "those signals, which are typically strong phishing indicators."
)