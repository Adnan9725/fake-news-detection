"""
Simple Fake News Detection backend (prototype).

Endpoints:
- GET  /health                   -> {"status": "ok"}
- GET  /news?query=tesla&from=2025-09-28&sortBy=publishedAt
                                  -> proxies NewsAPI and returns JSON
- POST /predict                  -> JSON {"text": "..."} returns {"prediction":"fake"/"real","score":float}
- POST /retrain                  -> JSON {"text":"...", "label":"fake"|"real"} to add one example and retrain
- GET  /model_info               -> info about current model (vocab size, classes)

Note: This is a prototype classifier trained on a very small synthetic dataset at startup.
Replace training pipeline with a real dataset for production (e.g., LIAR, FakeNewsNet, etc).
"""

import os
import threading
from flask import Flask, jsonify, request, abort
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import numpy as np
import joblib
from typing import List

# --------- CONFIG ----------
# You provided this NewsAPI URL/key. For security in production, keep the key in env vars.
NEWSAPI_KEY = "1cc29c6930734125b6024466a3daf24d"
NEWSAPI_BASE = "https://newsapi.org/v2/everything"
# bind host/port
HOST = "0.0.0.0"
PORT = 5000
# --------------------------

app = Flask(__name__)

# Minimal synthetic dataset - only for a quick prototype/demo.
# Replace with a real labeled dataset and proper training for production.

from flask import Flask, jsonify, request, abort, render_template

# existing imports...

INIT_TRAIN_TEXTS = [
    # real news style examples
    "Tesla announced quarterly delivery numbers and reported improved margins.",
    "The CEO of a major automaker confirmed a new factory will open in 2026.",
    "Scientists published a peer-reviewed paper showing improvements in battery chemistry.",
    "The central bank released the latest inflation numbers and commentary from policymakers.",
    "Local authorities confirmed that the wildfire was contained after three days of efforts.",
    # fake/misleading style examples
    "Celebrity endorses miracle EV battery that charges in 2 minutes — doctors stunned!",
    "Government secretly banning cars next month — spread this to save your car!",
    "This one trick will make your Tesla travel 500 miles on a single charge!",
    "Shocking: Eating these seeds will prevent COVID forever, study hidden by pharma.",
    "Investor guaranteed to double your money overnight using Tesla insider method."
]
INIT_TRAIN_LABELS = [
    "real", "real", "real", "real", "real",
    "fake", "fake", "fake", "fake", "fake"
]

# We'll keep an in-memory list of training examples so /retrain can add to it.
train_texts = list(INIT_TRAIN_TEXTS)
train_labels = list(INIT_TRAIN_LABELS)

# Build initial model pipeline
def build_pipeline():
    vect = TfidfVectorizer(strip_accents='unicode', max_df=0.9, min_df=1, ngram_range=(1,2))
    clf = LogisticRegression(max_iter=1000)
    pipe = Pipeline([("tfidf", vect), ("clf", clf)])
    return pipe

model_lock = threading.Lock()
model = build_pipeline()

def train_model():
    global model
    with model_lock:
        model = build_pipeline()
        model.fit(train_texts, train_labels)
        # optionally save model to disk
        joblib.dump(model, "fake_detector.joblib")
        print("Model trained on %d examples." % len(train_texts))

# Train at startup
train_model()

# -----------------------
# Helper utilities
# -----------------------
def proxy_newsapi(params: dict):
    """Call NewsAPI with params and return response JSON (or raise)."""
    headers = {"Accept": "application/json"}
    # ensure apiKey is present
    params = dict(params)  # copy
    params["apiKey"] = NEWSAPI_KEY
    resp = requests.get(NEWSAPI_BASE, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()

# -----------------------
# Routes
# -----------------------

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status":"ok"})

@app.route("/news", methods=["GET"])
def news_proxy():
    """
    Proxy to NewsAPI everything endpoint.
    Accepts any query string params and forwards them:
      e.g. /news?q=tesla&from=2025-09-28&sortBy=publishedAt
    Returns the NewsAPI JSON directly (acts as a simple backend proxy).
    """
    params = request.args.to_dict(flat=True)
    if not params.get("q"):
        # require at least a query term to avoid huge requests
        return jsonify({"error":"please provide a 'q' query parameter (e.g. ?q=tesla)"}), 400
    try:
        data = proxy_newsapi(params)
        # optionally, you can filter or sanitize data here before returning to frontend
        return jsonify(data)
    except requests.HTTPError as e:
        return jsonify({"error":"newsapi request failed", "detail": str(e), "status_code": e.response.status_code if e.response is not None else None}), 502
    except Exception as e:
        return jsonify({"error":"newsapi proxy error", "detail": str(e)}), 500

@app.route("/predict", methods=["POST"])
def predict():
    """
    Predicts fake vs real.
    Body JSON: {"text": "..."}
    Response: {"prediction":"fake"|"real", "score":float}
    """
    payload = request.get_json(force=True, silent=True)
    if not payload or "text" not in payload:
        return jsonify({"error":"POST JSON with 'text' field required"}), 400

    text = payload["text"]
    if not isinstance(text, str) or text.strip()=="":
        return jsonify({"error":"text must be a non-empty string"}), 400

    with model_lock:
        proba = model.predict_proba([text])[0]  # e.g. [0.2,0.8] depending on classes_
        classes = model.classes_
    # find index for 'fake' vs 'real'
    # We'll return the label with highest probability and the probability for that label
    idx = int(np.argmax(proba))
    pred_label = classes[idx]
    score = float(proba[idx])

    # Also include a small explanation of features that contributed (top TF-IDF tokens)
    # Simple approach: get vectorizer and show top tokens present in the text
    tfidf: TfidfVectorizer = model.named_steps["tfidf"]
    feature_names = tfidf.get_feature_names_out()
    x = tfidf.transform([text])
    # get top 5 tokens by tfidf value in this text
    coefs = x.toarray()[0]
    top_indices = coefs.argsort()[::-1][:5]
    top_tokens = [feature_names[i] for i in top_indices if coefs[i] > 0][:5]

    return jsonify({
        "prediction": pred_label,
        "score": score,
        "top_tokens_in_text": top_tokens
    })

@app.route("/retrain", methods=["POST"])
def retrain():
    """
    Add a single labeled example and retrain the model.
    Body JSON: {"text":"...", "label":"fake"|"real"}
    Returns model info after retraining.
    """
    payload = request.get_json(force=True, silent=True)
    if not payload or "text" not in payload or "label" not in payload:
        return jsonify({"error":"POST JSON with 'text' and 'label' required"}), 400
    text = payload["text"]
    label = payload["label"]
    if label not in ("fake","real"):
        return jsonify({"error":"label must be 'fake' or 'real'"}), 400

    # append and retrain in background thread to keep API responsive
    train_texts.append(text)
    train_labels.append(label)

    # retrain synchronously but inside lock so predict doesn't race
    train_model()
    return jsonify({"status":"retrained", "examples_count": len(train_texts)})

@app.route("/model_info", methods=["GET"])
def model_info():
    """Return small info about model (classes, training size, vocab size)."""
    with model_lock:
        vect = model.named_steps["tfidf"]
        clf = model.named_steps["clf"]
        vocab_size = len(vect.get_feature_names_out())
        classes = list(model.classes_)
    return jsonify({
        "classes": classes,
        "examples_count": len(train_texts),
        "vocab_size": vocab_size
    })

# -----------------------
# Run server
# -----------------------
if __name__ == "__main__":
    print(f"Starting backend on http://{HOST}:{PORT}")
    print("Endpoints: /health, /news, /predict, /retrain, /model_info")
    app.run(host=HOST, port=PORT, debug=True)