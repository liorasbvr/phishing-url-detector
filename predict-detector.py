import pandas as pd
import joblib
from app.features import extract_features, features_to_ordered_list

model = joblib.load("models/phishing_model.joblib")
columns = joblib.load("models/feature_columns.joblib")

test_urls = [
    ("https://www.google.com", "legit"),
    ("http://secure-login-paypal.verify-account-update.tk/index.php?user=confirm", "phishing"),
    ("https://github.com/anthropics", "legit"),
    ("http://192.168.1.1/login.php?redirect=http://bank-secure.com", "phishing"),
    ("https://www.jpmorganchase.com/careers", "legit"),
    ("https://www.baruch.cuny.edu", "legit"),
    ("http://paypal-secure-verification.xyz-login.com/signin", "phishing"),
    ("https://www.amazon.com", "legit"),
]

correct = 0
for url, expected in test_urls:
    feats = extract_features(url)
    row = features_to_ordered_list(feats, columns)
    X = pd.DataFrame([row], columns=columns)
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][pred])
    label = "PHISHING" if pred == 1 else "legitimate"
    is_right = (label == "PHISHING" and expected == "phishing") or (label == "legitimate" and expected == "legit")
    correct += is_right
    print(f"{label:10s} ({prob:.1%} conf)  expected={expected:9s}  {'OK' if is_right else 'MISS'}   {url}")

print(f"\n{correct}/{len(test_urls)} correct")