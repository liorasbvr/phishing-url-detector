# 🛡️ Phishing URL Detector

A real-time phishing URL classifier — 93.2% accuracy, built and debugged from scratch.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)

## What it does

You enter a URL, and the app predicts whether it's phishing or legitimate, along with a confidence score. It works entirely offline — the prediction is based on the structure of the URL itself (length, character patterns, domain formatting, etc.), not a live lookup.

***A legitimate site (google.com) correctly classified with high confidence.***

![Legitimate URL result](screenshots/legit-result.png)

***A spoofed PayPal login page correctly flagged as phishing.***

![Phishing URL result](screenshots/phishing-result.png)


## Why I built this

As a cybersecurity student, I wanted a project that involved a real dataset and a working end-to-end system, not just a script that runs once. Phishing detection was a good fit: there's strong public data available, and it's a practical, well-understood security problem.

## How it works

1. **Data** — 88,647 labeled URLs (58,000 legitimate, 30,647 phishing) from a public research dataset, each with structural features already extracted.
2. **Model** — a Random Forest classifier (scikit-learn), trained to separate phishing from legitimate URLs based on 98 features computed directly from the URL text.
3. **Serving** — a FastAPI backend exposes a `/predict` endpoint, and a Streamlit front end provides a simple interface for testing URLs without needing to call the API directly.

## A bug worth explaining

The first working version passed its test-set evaluation at 93% accuracy, but failed immediately in practice — it classified every URL as phishing, including google.com. Since the test-set score looked fine, the issue had to be in how live URLs were being converted into features, not in the model itself.

Comparing the feature values my code generated against the real averages in the training data turned up two issues:

- **Scheme handling** — the code included `http://`/`https://` in its calculations, but the training data appears not to. This added characters to every URL that the model was never trained to expect.
- **Missing-value handling** — the dataset uses `-1` to represent "not applicable" (e.g. no file path or query string), while the code defaulted to `0`. This silently corrupted around 30 features on every prediction.

After fixing both issues and re-testing against a set of known URLs, the model went from misclassifying everything to 8/8 correct, including catching fake PayPal/Apple lookalike domains.

The takeaway: a good test-set score only validates the training pipeline — it doesn't guarantee the live system actually works the same way. Verifying against real, known inputs is what caught this.

![Extracted features view](screenshots/features-view.png)

## Results

| Metric | Score |
|---|---|
| Accuracy | 93.21% |
| Precision | 87.55% |
| Recall | 93.69% |
| F1 Score | 0.9051 |

Measured on a held-out test set of 17,730 URLs (trained on 70,917).

## Limitations

- No live network signals (DNS, SSL certificate status, domain age) — these are strong phishing indicators but require a network lookup, which this offline version doesn't perform.
- Shortened URLs (e.g. bit.ly links) are a known weak spot, since the real destination is hidden from text-based analysis.

## Running it locally

\`\`\`bash
git clone https://github.com/liorasbvr/phishing-url-detector.git
cd phishing-url-detector
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/GregaVrbancic/Phishing-Dataset/master/dataset_full.csv', 'data/phishing_raw.csv')"

python train.py
uvicorn app.main:app --reload
streamlit run app/streamlit_app.py
\`\`\`

## Dataset

[GregaVrbancic/Phishing-Dataset](https://github.com/GregaVrbancic/Phishing-Dataset) — 88,647 labeled URLs, 111 pre-extracted features.