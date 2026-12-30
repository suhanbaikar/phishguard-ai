import csv
import hashlib
import hmac
import io
import os
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    make_response,
    redirect,
    render_template_string,
    request,
    send_file,
)
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

DB_PATH = os.environ.get("SCAN_DB_PATH", "scan_logs.db")
ADMIN_KEY = os.environ.get("ADMIN_KEY", "")
SECRET_KEY = os.environ.get("SECRET_KEY") or ADMIN_KEY or "phishguard-dev-secret"
ADMIN_PATH = "/" + os.environ.get("ADMIN_PATH", "admin").strip("/")
if ADMIN_PATH == "/":
    ADMIN_PATH = "/admin"

ADMIN_COOKIE_NAME = "pg_admin_auth"
ADMIN_COOKIE_TTL = 60 * 60 * 8  # 8 hours

MODEL_NAME = "Random Forest (runtime fallback)"

FEATURE_COLUMNS = [
    "url_len",
    "host_len",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "has_at",
    "has_ip",
    "is_https",
    "suspicious_tld",
    "suspicious_keywords",
]

SUSPICIOUS_TLDS = {".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip", ".click"}
SUSPICIOUS_KEYWORDS = (
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "wallet",
    "confirm",
    "signin",
    "auth",
)


def _extract_features(url: str) -> list[float]:
    raw = (url or "").strip()
    lower = raw.lower()
    parsed = urlparse(lower if "://" in lower else f"http://{lower}")
    host = (parsed.hostname or "").strip()

    parts = host.split(".")
    tld = f".{parts[-1]}" if len(parts) >= 2 else ""
    is_ip = 1.0 if host.replace(".", "").isdigit() and len(parts) == 4 else 0.0

    return [
        float(len(raw)),
        float(len(host)),
        float(host.count(".")),
        float(host.count("-")),
        float(sum(ch.isdigit() for ch in raw)),
        1.0 if "@" in raw else 0.0,
        is_ip,
        1.0 if parsed.scheme == "https" else 0.0,
        1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        float(sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower)),
    ]


def _build_fallback_model() -> RandomForestClassifier:
    samples = [
        # Safe-like URLs (0)
        "https://github.com",
        "https://www.python.org/doc",
        "https://developer.mozilla.org/en-US/docs/Web",
        "https://stackoverflow.com/questions",
        "https://www.wikipedia.org/wiki/URL",
        "https://docs.render.com/web-services",
        "https://www.example1.org/docs",
        "https://mu.ac.in",
        # Phishing-like URLs (1)
        "http://secure-login-verify.tk/auth",
        "http://login-verify-1.tk/auth",
        "http://paypal--accounts.com/signin",
        "http://192.168.1.50/verify/account",
        "http://update-banking-auth.xyz/confirm",
        "http://free-wallet-signin.gq/login",
        "http://user@account-security-check.ml/update",
        "http://support-confirm-id.cf/auth",
    ]
    labels = [0] * 8 + [1] * 8
    X = np.array([_extract_features(u) for u in samples], dtype=np.float64)
    clf = RandomForestClassifier(n_estimators=80, random_state=42)
    clf.fit(X, labels)
    return clf


MODEL = _build_fallback_model()


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_utc TEXT NOT NULL,
                source TEXT NOT NULL,
                target TEXT NOT NULL,
                label TEXT NOT NULL,
                risk_score REAL NOT NULL,
                model_name TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _log_scan(source: str, target: str, label: str, risk_score: float, model_name: str) -> None:
    _init_db()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO scan_logs (created_utc, source, target, label, risk_score, model_name)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, source, target, label, round(float(risk_score), 4), model_name),
        )
        conn.commit()


def _predict_url(url: str) -> dict:
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL is empty")

    X = np.array([_extract_features(cleaned)], dtype=np.float64)
    proba = MODEL.predict_proba(X)[0]
    risk_score = float(proba[1]) if len(proba) > 1 else float(MODEL.predict(X)[0])
    label = "phishing" if risk_score >= 0.5 else "safe"

    return {
        "url": cleaned,
        "label": label,
        "risk_score": round(risk_score, 2),
        "model_name": MODEL_NAME,
    }


def _decode_qr_bytes(file_bytes: bytes) -> str | None:
    if not file_bytes:
        return None

    # 1. Primary: zxing-cpp + Pillow (handles borderless & dense QRs well)
    try:
        import zxingcpp  # type: ignore
        from PIL import Image, ImageOps  # type: ignore

        pil_img = Image.open(io.BytesIO(file_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")

        variants = [
            pil_img,
            ImageOps.expand(pil_img, border=60, fill=(255, 255, 255)),
            ImageOps.expand(pil_img.convert("L"), border=60, fill=255).convert("RGB"),
        ]
        for variant in variants:
            results = zxingcpp.read_barcodes(variant)
            for res in results:
                if res.text and res.text.strip():
                    return res.text.strip()
    except Exception as exc:
        print(f"[WARN] zxing-cpp QR decode skipped/failed: {exc}", file=sys.stderr, flush=True)

    # 2. Fallback: OpenCV multi-pass with border padding, Otsu threshold & upscaling
    try:
        import cv2  # type: ignore

        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        detector = cv2.QRCodeDetector()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        padded_color = cv2.copyMakeBorder(
            img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        padded_thresh = cv2.copyMakeBorder(
            thresh, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255
        )

        candidates = [
            img,
            padded_color,
            padded_thresh,
            cv2.resize(padded_thresh, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST),
        ]

        for candidate in candidates:
            data, _, _ = detector.detectAndDecode(candidate)
            if data and data.strip():
                return data.strip()

            ok, decoded_info, _, _ = detector.detectAndDecodeMulti(candidate)
            if ok and decoded_info:
                for item in decoded_info:
                    if item and item.strip():
                        return item.strip()
    except Exception as exc:
        print(f"[WARN] OpenCV QR decode failed: {exc}", file=sys.stderr, flush=True)

    return None


def _sign_admin_token(exp_ts: int) -> str:
    msg = f"admin:{exp_ts}".encode("utf-8")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"{exp_ts}.{sig}"


def _has_valid_admin_cookie() -> bool:
    if not ADMIN_KEY:
        return True
    token = request.cookies.get(ADMIN_COOKIE_NAME, "")
    if "." not in token:
        return False
    exp_str, sig = token.split(".", 1)
    try:
        exp_ts = int(exp_str)
    except ValueError:
        return False
    if exp_ts < int(time.time()):
        return False
    expected = _sign_admin_token(exp_ts).split(".", 1)[1]
    return hmac.compare_digest(sig, expected)


def _check_admin_auth() -> bool:
    if not ADMIN_KEY:
        return True
    if _has_valid_admin_cookie():
        return True
    header_key = request.headers.get("X-Admin-Key", "")
    return bool(header_key) and hmac.compare_digest(header_key, ADMIN_KEY)


INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PhishGuard AI</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
    .wrap { max-width: 540px; margin: 0 auto; }
    .sub { color: #94a3b8; margin-top: -6px; margin-bottom: 18px; font-size: 0.95rem; }
    .card { background: #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 16px; }
    input[type=text], input[type=file] { width: 100%; box-sizing: border-box; padding: 10px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; margin-bottom: 12px; }
    button { width: 100%; padding: 12px; border: 0; border-radius: 8px; background: #38bdf8; color: #0f172a; font-weight: 700; cursor: pointer; }
    .result-box { background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; margin-bottom: 10px; }
    .badge.safe { background: #14532d; color: #dcfce7; }
    .badge.danger { background: #7f1d1d; color: #fee2e2; }
    .badge.info { background: #1e3a8a; color: #dbeafe; }
    .row { margin: 6px 0; word-break: break-word; line-height: 1.4; }
    .muted { color: #94a3b8; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>PhishGuard AI</h1>
    <p class="sub">Engine: <strong>{{ model_name }}</strong></p>

    <div class="card">
      <h2>Scan URL</h2>
      <form id="url-form">
        <input type="text" id="url-input" placeholder="https://example.com/login" required>
        <button type="submit">Analyze URL</button>
      </form>
    </div>

    <div class="card">
      <h2>Scan QR Code Image</h2>
      <form id="qr-form" enctype="multipart/form-data">
        <input type="file" id="qr-file" accept="image/*" required>
        <button type="submit">Decode &amp; Analyze QR</button>
      </form>
    </div>

    <div class="card">
      <h2>Result</h2>
      <div id="result" class="result-box">
        <span class="muted">No scan yet.</span>
      </div>
    </div>
  </div>
  <script>
    const resultEl = document.getElementById("result");

    function renderResult(data, ok) {
      if (!data || typeof data !== "object") {
        resultEl.innerHTML = `<div class="badge danger">Error</div><div class="row">Unexpected response.</div>`;
        return;
      }

      if (!ok || data.error) {
        const msg = data.detail || data.error || "Scan failed.";
        resultEl.innerHTML = `<div class="badge danger">Error</div><div class="row" id="res-err"></div>`;
        document.getElementById("res-err").textContent = String(msg);
        return;
      }

      const label = String(data.label || "unknown").toLowerCase();
      let badgeClass = "badge info";
      let title = "Notice";
      if (label === "safe") {
        badgeClass = "badge safe";
        title = "Safe";
      } else if (label === "phishing") {
        badgeClass = "badge danger";
        title = "Suspicious / Phishing";
      } else if (label === "non_url_payment_qr") {
        badgeClass = "badge info";
        title = "UPI Payment QR";
      }

      const scoreText = (typeof data.risk_score === "number")
        ? `${Math.round(data.risk_score * 100)}% (${data.risk_score})`
        : "Skipped";
      const sourceText = data.decoded_from_qr ? "QR Code" : "Direct URL";
      const targetText = data.url || data.decoded_from_qr || "";
      const engineText = data.model_name || data.note || "Rule guard";

      resultEl.innerHTML = `
        <div class="${badgeClass}">${title}</div>
        <div class="row"><strong>Target:</strong> <span id="res-target"></span></div>
        <div class="row"><strong>Risk Score:</strong> <span id="res-score"></span></div>
        <div class="row"><strong>Source:</strong> <span id="res-source"></span></div>
        <div class="row"><strong>Engine:</strong> <span id="res-engine"></span></div>
      `;

      document.getElementById("res-target").textContent = targetText;
      document.getElementById("res-score").textContent = scoreText;
      document.getElementById("res-source").textContent = sourceText;
      document.getElementById("res-engine").textContent = engineText;
    }

    document.getElementById("url-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      resultEl.innerHTML = `<span class="muted">Analyzing URL...</span>`;
      const url = document.getElementById("url-input").value.trim();
      const res = await fetch("/scan", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({url})
      });
      const data = await res.json().catch(() => ({error: "invalid_json"}));
      renderResult(data, res.ok);
    });

    document.getElementById("qr-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      resultEl.innerHTML = `<span class="muted">Decoding &amp; analyzing QR...</span>`;
      const file = document.getElementById("qr-file").files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/scan-qr", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({error: "invalid_json"}));
      renderResult(data, res.ok);
    });
  </script>
</body>
</html>"""


ADMIN_LOGIN_HTML = """<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Admin Login — PhishGuard AI</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }
    .box { max-width: 380px; margin: 48px auto; background: #1e293b; padding: 22px; border-radius: 12px; }
    input[type=password] { width: 100%; box-sizing: border-box; padding: 10px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; margin: 12px 0; }
    button { width: 100%; padding: 11px; border: 0; border-radius: 8px; background: #38bdf8; color: #0f172a; font-weight: 700; cursor: pointer; }
    .err { color: #fca5a5; margin-bottom: 10px; }
  </style>
</head>
<body>
  <div class="box">
    <h2>Admin Access</h2>
    {% if error %}<div class="err">{{ error }}</div>{% endif %}
    <form method="post">
      <label for="pw">Password</label>
      <input id="pw" type="password" name="password" autocomplete="current-password" required>
      <button type="submit">Unlock Logs</button>
    </form>
  </div>
</body>
</html>"""


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.get("/")
def index():
    _init_db()
    return render_template_string(INDEX_HTML, model_name=MODEL_NAME)


@app.post("/scan")
def scan_url():
    payload = request.get_json(silent=True) or {}
    url = (payload.get("url") or request.form.get("url") or "").strip()
    if not url:
        return jsonify({"error": "missing_url"}), 400

    pred = _predict_url(url)
    _log_scan("url", pred["url"], pred["label"], pred["risk_score"], pred["model_name"])
    return jsonify(pred)


@app.post("/scan-qr")
def scan_qr():
    upload = request.files.get("file") or request.files.get("qr")
    if upload is None:
        return jsonify({"error": "missing_file"}), 400

    file_bytes = upload.read()
    decoded = _decode_qr_bytes(file_bytes)
    if not decoded:
        return jsonify({"error": "qr_decode_failed", "detail": "Could not read QR code image."}), 400

    lower = decoded.lower()
    if lower.startswith("upi://"):
        payload = {
            "decoded_from_qr": decoded,
            "label": "non_url_payment_qr",
            "risk_score": None,
            "note": "UPI payment QR detected; URL phishing model skipped.",
        }
        _log_scan("qr", decoded, "non_url_payment_qr", 0.0, "rule (upi_guard)")
        return jsonify(payload)

    pred = _predict_url(decoded)
    _log_scan("qr", decoded, pred["label"], pred["risk_score"], pred["model_name"])
    return jsonify({"decoded_from_qr": decoded, **pred})


@app.route(ADMIN_PATH, methods=["GET", "POST"])
def admin_logs():
    if ADMIN_KEY and request.method == "POST":
        submitted = request.form.get("password", "")
        if hmac.compare_digest(submitted, ADMIN_KEY):
            exp_ts = int(time.time()) + ADMIN_COOKIE_TTL
            resp = make_response(redirect(ADMIN_PATH))
            resp.set_cookie(
                ADMIN_COOKIE_NAME,
                _sign_admin_token(exp_ts),
                max_age=ADMIN_COOKIE_TTL,
                httponly=True,
                samesite="Lax",
                path=ADMIN_PATH,
                secure=request.is_secure,
            )
            return resp
        return render_template_string(ADMIN_LOGIN_HTML, error="Invalid password."), 401

    if ADMIN_KEY and not _has_valid_admin_cookie():
        return render_template_string(ADMIN_LOGIN_HTML, error=None), 401

    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, created_utc, source, target, label, risk_score, model_name
            FROM scan_logs
            ORDER BY id DESC
            LIMIT 200
            """
        ).fetchall()

    html_rows = "\n".join(
        f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td>"
        f"<td>{r[4]}</td><td>{r[5]}</td><td>{r[6]}</td></tr>"
        for r in rows
    )
    export_url = f"{ADMIN_PATH}/export"
    logout_url = f"{ADMIN_PATH}/logout"

    return render_template_string(
        """<!doctype html>
        <html><head><title>PhishGuard Admin Logs</title></head>
        <body style="font-family:system-ui,sans-serif;padding:20px;">
          <h1>PhishGuard Admin Logs</h1>
          <p><a href="/">Back to Scanner</a> | <a href="{{ export_url }}">Export CSV</a> | <a href="{{ logout_url }}">Logout</a></p>
          <table border="1" cellpadding="6" cellspacing="0">
            <thead>
              <tr><th>ID</th><th>Time (UTC)</th><th>Source</th><th>Target</th><th>Label</th><th>Risk</th><th>Model</th></tr>
            </thead>
            <tbody>{{ html_rows|safe }}</tbody>
          </table>
        </body></html>""",
        html_rows=html_rows,
        export_url=export_url,
        logout_url=logout_url,
    )


@app.get(f"{ADMIN_PATH}/logout")
def admin_logout():
    resp = make_response(redirect(ADMIN_PATH))
    resp.delete_cookie(ADMIN_COOKIE_NAME, path=ADMIN_PATH)
    return resp


@app.get(f"{ADMIN_PATH}/export")
def export_csv():
    if not _check_admin_auth():
        return jsonify({"error": "unauthorized"}), 401

    _init_db()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "created_utc", "source", "target", "label", "risk_score", "model_name"])

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT id, created_utc, source, target, label, risk_score, model_name
            FROM scan_logs
            ORDER BY id ASC
            """
        ).fetchall()
        writer.writerows(rows)

    mem = io.BytesIO(buf.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="scan_logs.csv")


@app.errorhandler(500)
def handle_500(exc):
    tb = traceback.format_exc()
    print(tb, file=sys.stderr, flush=True)
    if request.is_json or request.path.startswith("/scan"):
        return jsonify({"error": "internal_server_error", "detail": str(exc)}), 500
    return Response(f"<pre>{tb}</pre>", status=500, mimetype="text/html")


if __name__ == "__main__":
    _init_db()
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
