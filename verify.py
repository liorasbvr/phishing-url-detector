import pandas as pd
import joblib
from app.features import extract_features

df = pd.read_csv("data/phishing_raw.csv")
cols = joblib.load("models/feature_columns.joblib")
legit_avg = df[df["phishing"] == 0][cols].mean()

feats = extract_features("https://www.google.com")

print("length_url     mine:", feats["length_url"], "| legit avg:", round(legit_avg["length_url"], 2))
print("qty_slash_url  mine:", feats["qty_slash_url"], "| legit avg:", round(legit_avg["qty_slash_url"], 2))
print("directory_length mine:", feats["directory_length"], "| legit avg:", round(legit_avg["directory_length"], 2))