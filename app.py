import csv
import io
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request
from sklearn.ensemble import RandomForestClassifier

APP_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = APP_DIR / "phishing_bundle_v1.joblib"

SUSPICIOUS_TOKENS = {
    "login", "verify", "update", "signin", "confirm", "password",
    "free", "bonus", "prize", "wallet", "kyc", "account", "security",
}
RISKY_TLDS = {".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip"}


def _fallback_extract_features(raw_url: str) -> dict:
    u = (raw_url or "").strip()
    if u and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u = "http://" + u
    parsed = urlparse(u)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    query = (parsed.query or "").lower()
    full = u.lower()
    tld = "." + host.rsplit(".", 1)[-1] if "." in host else ""
    words = set(re.findall(r"[a-z0-9]+", f"{host} {path} {query}"))
    host_parts = [p for p in host.split(".") if p]

    return {
        "url_len": float(len(full)),
        "dots": float(full.count(".")),
        "query_len": float(len(query)),
        "is_https": float(parsed.scheme == "https"),
        "is_ip_host": float(bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host))),
        "is_punycode": float("xn--" in host),
        "suspicious_tokens": float(len(words & SUSPICIOUS_TOKENS)),
        "subdomain_depth": float(max(0, len(host_parts) - 2)),
        "has_at_symbol": float("@" in full),
        "hyphen_count": float(host.count("-")),
        "digit_count": float(sum(ch.isdigit() for ch in full)),
        "path_depth": float(len([seg for seg in path.split("/") if seg])),
        "risky_tld": float(tld in RISKY_TLDS),
        "has_port": float(parsed.port is not None),
    }


def _get_feature_extractor():
    try:
        from features import extract_features  # type: ignore
        return extract_features
    except Exception:
        return _fallback_extract_features


def _to_numeric_row(raw_url: str) -> dict:
    extract_fn = _get_feature_extractor()
    feat = extract_fn(raw_url)
    if isinstance(feat, tuple):
        feat = feat[0]
    if not isinstance(feat, dict):
        return {"value": float(feat)}

    row = {}
    for key, val in feat.items():
        if isinstance(val, bool):
            row[str(key)] = float(int(val))
        elif isinstance(val, (int, float, np.number)):
            fval = float(val)
            row[str(key)] = 0.0 if np.isnan(fval) or np.isinf(fval) else fval
        elif isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if isinstance(sub_v, (int, float, bool, np.number)):
                    fval = float(sub_v)
                    row[f"{key}_{sub_k}"] = 0.0 if np.isnan(fval) or np.isinf(fval) else fval
    return row


def _build_fallback_bundle() -> dict:
    safe_urls = [f"https://www.example{i}.org/docs/guide?page={i}" for i in range(1, 40)]
    phish_urls = [
        f"http://secure-login-verify-{i}.tk/auth?kyc=1" for i in range(1, 40)
    ]
    rows = [(_to_numeric_row(u), 0) for u in safe_urls] + [
        (_to_numeric_row(u), 1) for u in phish_urls
    ]
    X = pd.DataFrame([r[0] for r in rows]).fillna(0.0)
    X = X.select_dtypes(include=[np.number])
    y = np.array([r[1] for r in rows], dtype=int)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)

    return {
        "model": clf,
        "feature_names": list(X.columns),
        "threshold": 0.5,
        "model_name": "Random Forest (runtime fallback)",
    }


def _load_bundle() -> dict:
    if BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(BUNDLE_PATH)
            if isinstance(bundle, dict) and "model" in bundle:
                bundle.setdefault("threshold", 0.5)
                bundle.setdefault("model_name", "PhishGuard Bundle v1")
                return bundle
        except Exception as exc:
            print(f"[WARN] Failed to load {BUNDLE_PATH}: {exc}. Using runtime fallback.")
    else:
        print(f"[WARN] {BUNDLE_PATH} not found. Using runtime fallback.")
    return _build_fallback_bundle()


BUNDLE = _load_bundle()


def _init_db_path() -> Path:
    for candidate in (APP_DIR / "scan_logs.db", Path("/tmp/scan_logs.db")):
        try:
            conn = sqlite3.connect(candidate)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    label TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    model_name TEXT NOT NULL
                )
                """
            )
            conn.commit()
            conn.close()
            return candidate
        except Exception:
            continue
    return Path("/tmp/scan_logs.db")


DB_PATH = _init_db_path()


def _log_scan(source: str, target: str, label: str, risk_score: float) -> None:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            INSERT INTO scan_logs (created_at, source, target, label, risk_score, model_name)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                source,
                target[:500],
                label,
                round(float(risk_score), 4),
                str(BUNDLE.get("model_name", "unknown")),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        print(f"[WARN] Failed to write scan log: {exc}")


def _predict_url(raw_url: str) -> dict:
    row = _to_numeric_row(raw_url)
    feature_names = BUNDLE.get("feature_names") or list(row.keys())
    X = pd.DataFrame([{col: row.get(col, 0.0) for col in feature_names}]).fillna(0.0)
    X = X.select_dtypes(include=[np.number])

    model = BUNDLE["model"]
    threshold = float(BUNDLE.get("threshold", 0.5))

    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0][1])
    else:
        pred = int(model.predict(X)[0])
        proba = 1.0 if pred == 1 else 0.0

    label = "phishing" if proba >= threshold else "safe"
    return {
        "url": raw_url,
        "label": label,
        "risk_score": round(proba, 4),
        "model_name": BUNDLE.get("model_name", "unknown"),
    }


def _decode_qr_bytes(file_bytes: bytes) -> str | None:
    try:
        import cv2  # type: ignore

        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            detector = cv2.QRCodeDetector()
            data, _, _ = detector.detectAndDecode(img)
            if data:
                return data.strip()
    except Exception:
        pass
    return None


app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-me")

INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PhishGuard AI</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }
    .card { background: #1e293b; padding: 1.25rem; border-radius: 12px; margin-bottom: 1rem; }
    input, button { width: 100%; padding: 0.7rem; margin-top: 0.5rem; border-radius: 8px; border: 1px solid #334155; box-sizing: border-box; }
    input { background: #0f172a; color: #f8fafc; }
    button { background: #38bdf8; color: #0f172a; font-weight: 700; cursor: pointer; }
    a { color: #38bdf8; }
    pre { background: #0f172a; padding: 0.75rem; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>PhishGuard AI</h1>
  <p>Active model: <strong>{{ model_name }}</strong> | <a href="/admin">Admin Logs</a> | <a href="/admin/export">Export CSV</a></p>

  <div class="card">
    <h3>Scan URL</h3>
    <form method="post" action="/scan">
      <input type="text" name="url" placeholder="https://example.com/login" required>
      <button type="submit">Analyze URL</button>
    </form>
  </div>

  <div class="card">
    <h3>Scan QR Code Image</h3>
    <form method="post" action="/scan-qr" enctype="multipart/form-data">
      <input type="file" name="qr_image" accept="image/*" required>
      <button type="submit">Decode & Analyze QR</button>
    </form>
  </div>

  {% if result %}
  <div class="card">
    <h3>Result</h3>
    <pre>{{ result | tojson(indent=2) }}</pre>
  </div>
  {% endif %}
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(INDEX_HTML, model_name=BUNDLE.get("model_name", "unknown"), result=None)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": BUNDLE.get("model_name", "unknown")})


@app.post("/scan")
def scan_url():
    raw_url = (request.form.get("url") or (request.get_json(silent=True) or {}).get("url") or "").strip()
    if not raw_url:
        return jsonify({"error": "url is required"}), 400
    result = _predict_url(raw_url)
    _log_scan("url", raw_url, result["label"], result["risk_score"])
    if request.is_json:
        return jsonify(result)
    return render_template_string(INDEX_HTML, model_name=BUNDLE.get("model_name", "unknown"), result=result)


@app.post("/scan-qr")
def scan_qr():
    upload = request.files.get("qr_image")
    if not upload:
        return jsonify({"error": "qr_image is required"}), 400
    decoded = _decode_qr_bytes(upload.read())
    if not decoded:
        result = {"error": "Could not decode QR code in uploaded image."}
        return render_template_string(INDEX_HTML, model_name=BUNDLE.get("model_name", "unknown"), result=result), 400
    result = _predict_url(decoded)
    result["decoded_from_qr"] = decoded
    _log_scan("qr", decoded, result["label"], result["risk_score"])
    return render_template_string(INDEX_HTML, model_name=BUNDLE.get("model_name", "unknown"), result=result)


@app.get("/admin")
def admin():
    admin_key = os.environ.get("ADMIN_KEY")
    if admin_key and request.args.get("key") != admin_key:
        return Response("Unauthorized", status=401)
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, created_at, source, target, label, risk_score, model_name FROM scan_logs ORDER BY id DESC LIMIT 200"
    ).fetchall()
    conn.close()
    html = [
        "<h2>PhishGuard Admin Logs</h2>",
        '<p><a href="/">Back to Scanner</a> | <a href="/admin/export">Export CSV</a></p>',
        "<table border='1' cellpadding='6' cellspacing='0'>",
        "<tr><th>ID</th><th>Time (UTC)</th><th>Source</th><th>Target</th><th>Label</th><th>Risk</th><th>Model</th></tr>",
    ]
    for r in rows:
        html.append(
            f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td>{r[4]}</td><td>{r[5]}</td><td>{r[6]}</td></tr>"
        )
    html.append("</table>")
    return "".join(html)


@app.get("/admin/export")
def admin_export():
    admin_key = os.environ.get("ADMIN_KEY")
    if admin_key and request.args.get("key") != admin_key:
        return Response("Unauthorized", status=401)
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, created_at, source, target, label, risk_score, model_name FROM scan_logs ORDER BY id DESC"
    ).fetchall()
    conn.close()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "created_at", "source", "target", "label", "risk_score", "model_name"])
    writer.writerows(rows)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=scan_logs.csv"},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
