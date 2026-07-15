"""
Train a phishing URL classifier on the GregaVrbancic Phishing-Dataset
(88,647 URLs, 111 pre-extracted lexical/host-based features).
Saves the trained model + feature column order for use by the API.
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_PATH = "data/phishing_raw.csv"
MODEL_PATH = "models/phishing_model.joblib"
COLUMNS_PATH = "models/feature_columns.joblib"

# Features that require a live network call (DNS, WHOIS, TLS, Google index).
# Excluded so the model only ever sees features we can honestly compute
# offline from the URL string alone -- keeps training and serving consistent.
NETWORK_DEPENDENT_COLUMNS = [
    "time_response", "domain_spf", "asn_ip", "time_domain_activation",
    "time_domain_expiration", "qty_ip_resolved", "qty_nameservers",
    "qty_mx_servers", "ttl_hostname", "tls_ssl_certificate",
    "qty_redirects", "url_google_index", "domain_google_index",
]

def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    y = df["phishing"]
    X = df.drop(columns=["phishing"] + NETWORK_DEPENDENT_COLUMNS)
    print(f"Using {X.shape[1]} offline-computable features (dropped {len(NETWORK_DEPENDENT_COLUMNS)} network-dependent ones)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    print("\n--- Held-out test set results (real, measured) ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(list(X.columns), COLUMNS_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved feature column order to {COLUMNS_PATH}")

    with open("models/metrics.txt", "w") as f:
        f.write(f"Test set size: {len(X_test)}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall: {rec:.4f}\n")
        f.write(f"F1 score: {f1:.4f}\n")
        f.write(f"Confusion matrix: {cm.tolist()}\n")

if __name__ == "__main__":
    main()