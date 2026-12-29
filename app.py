import csv
import io
import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from db import get_stats_and_logs, init_db, log_scan
from features import extract_features, normalize_url

app = Flask(__name__)
init_db()

BUNDLE = joblib.load("phishing_bundle_v1.joblib")
MODEL = BUNDLE["model"]
NAMES = BUNDLE["feature_names"]
THRESH = BUNDLE["threshold"]
MODEL_NAME = BUNDLE.get("model_name", "ML")
COMP = BUNDLE.get("comparison", {})

def predict_url(raw_url, source="web"):
    url = normalize_url(raw_url)
    if not url or "." not in url:
        return None, "Enter a valid URL."
    feats, reasons = extract_features(url)
    row = pd.DataFrame([[feats[k] for k in NAMES]], columns=NAMES)
    prob = float(MODEL.predict_proba(row)[0][1])
    score = round(prob * 100, 1)
    verdict = "PHISHING" if prob >= THRESH else "SAFE"
    log_scan(url, source, verdict, score, reasons)
    return {
        "url": url,
        "source": source,
        "verdict": verdict,
        "risk_score": score,
        "reasons": reasons,
        "model_name": MODEL_NAME,
    }, None

@app.route("/", methods=["GET", "POST"])
def index():
    res = err = None
    if request.method == "POST":
        res, err = predict_url(request.form.get("url", ""), request.form.get("source", "web"))
    return render_template("index.html", result=res, error=err, model_name=MODEL_NAME)

@app.route("/api/scan", methods=["POST"])
def api_scan():
    data = request.get_json(silent=True) or {}
    res, err = predict_url(data.get("url", ""), data.get("source", "api"))
    return (jsonify({"error": err}), 400) if err else jsonify(res)

@app.route("/admin")
def admin():
    stats, logs = get_stats_and_logs()
    return render_template("admin.html", stats=stats, logs=logs, comparison=COMP, model_name=MODEL_NAME)

@app.route("/admin/export")
def export_csv():
    _, logs = get_stats_and_logs(1000)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ID", "URL", "Source", "Verdict", "Risk %", "Reasons", "Timestamp"])
    for r in logs:
        w.writerow([r["id"], r["url"], r["source"], r["verdict"], r["risk_score"], r["reasons"], r["created_at"]])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=scan_logs.csv"},
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
