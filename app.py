import csv
import hashlib
import hmac
import io
import os
import sqlite3
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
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

MODEL_BUNDLE_PATH = Path(
    os.environ.get("MODEL_BUNDLE_PATH", "models/phishing_bundle_v1.joblib")
)
MODEL_BUNDLE_URL = os.environ.get("MODEL_BUNDLE_URL", "").strip()
REQUIRE_BUNDLE = os.environ.get("REQUIRE_BUNDLE", "1").strip() == "1"

FALLBACK_MODEL_NAME = "Random Forest (runtime fallback)"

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

MODEL_RUNTIME: dict[str, Any] = {
    "model": None,
    "feature_names": None,
    "threshold": 0.5,
    "model_name": FALLBACK_MODEL_NAME,
    "sklearn_version": None,
    "comparison": None,
    "source": "uninitialized",
    "error": None,
}

MODEL_NAME = FALLBACK_MODEL_NAME


def _extract_feature_map(url: str) -> dict[str, float]:
    raw = (url or "").strip()
    lower = raw.lower()
    parsed = urlparse(lower if "://" in lower else f"http://{lower}")
    host = (parsed.hostname or "").strip()

    parts = host.split(".")
    tld = f".{parts[-1]}" if len(parts) >= 2 else ""
    is_ip = 1.0 if host.replace(".", "").isdigit() and len(parts) == 4 else 0.0

    return {
        "url_len": float(len(raw)),
        "host_len": float(len(host)),
        "num_dots": float(host.count(".")),
        "num_hyphens": float(host.count("-")),
        "num_digits": float(sum(ch.isdigit() for ch in raw)),
        "has_at": 1.0 if "@" in raw else 0.0,
        "has_ip": is_ip,
        "is_https": 1.0 if parsed.scheme == "https" else 0.0,
        "suspicious_tld": 1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        "suspicious_keywords": float(sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower)),
    }


def _extract_features(url: str) -> list[float]:
    fmap = _extract_feature_map(url)
    names = MODEL_RUNTIME["feature_names"] or FEATURE_COLUMNS
    return [float(fmap.get(name, 0.0)) for name in names]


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
    X = np.array([_extract_feature_map(u) for u in samples], dtype=object)
    X_arr = np.array(
        [[row[name] for name in FEATURE_COLUMNS] for row in X], dtype=np.float64
    )
    clf = RandomForestClassifier(n_estimators=80, random_state=42)
    clf.fit(X_arr, labels)
    return clf


def _download_bundle_if_needed(dest: Path, url: str) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    if not url:
        raise FileNotFoundError(
            f"Model bundle missing at {dest} and MODEL_BUNDLE_URL is not set."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".joblib.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "PhishGuardAI/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
        out.write(resp.read())
    os.replace(tmp_path, dest)


def init_model() -> None:
    global MODEL_NAME
    try:
        _download_bundle_if_needed(MODEL_BUNDLE_PATH, MODEL_BUNDLE_URL)
        bundle = joblib.load(MODEL_BUNDLE_PATH)
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError("Invalid bundle: expected a dict containing 'model'.")

        raw_names = bundle.get("feature_names")
        feature_names = list(raw_names) if raw_names is not None else None

        MODEL_RUNTIME.update(
            {
                "model": bundle["model"],
                "feature_names": feature_names,
                "threshold": float(bundle.get("threshold", 0.5)),
                "model_name": str(bundle.get("model_name", "phishing_bundle_v1")),
                "sklearn_version": bundle.get("sklearn_version"),
                "comparison": bundle.get("comparison"),
                "source": "bundle",
                "error": None,
            }
        )
        MODEL_NAME = MODEL_RUNTIME["model_name"]
        print(
            f"[PhishGuard] ACTIVE MODEL: bundle ({MODEL_NAME}, "
            f"threshold={MODEL_RUNTIME['threshold']})",
            flush=True,
        )
    except Exception as exc:
        MODEL_RUNTIME["error"] = str(exc)
        print(f"[PhishGuard] BUNDLE LOAD FAILED: {exc}", file=sys.stderr, flush=True)
        if REQUIRE_BUNDLE:
            raise RuntimeError(
                f"Strict bundle mode failed to load {MODEL_BUNDLE_PATH}: {exc}"
            ) from exc

        MODEL_RUNTIME.update(
            {
                "model": _build_fallback_model(),
                "feature_names": None,
                "threshold": 0.5,
                "model_name": FALLBACK_MODEL_NAME,
                "sklearn_version": None,
                "comparison": None,
                "source": "fallback",
            }
        )
        MODEL_NAME = FALLBACK_MODEL_NAME
        print("[PhishGuard] ACTIVE MODEL: fallback", flush=True)


init_model()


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


def _log_scan(
    source: str, target: str, label: str, risk_score: float, model_name: str
) -> None:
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

    if MODEL_RUNTIME["model"] is None:
        init_model()

    model = MODEL_RUNTIME["model"]
    threshold = float(MODEL_RUNTIME["threshold"])
    X = np.array([_extract_features(cleaned)], dtype=np.float64)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        risk_score = float(proba[1]) if len(proba) > 1 else float(model.predict(X)[0])
    else:
        risk_score = float(model.predict(X)[0])

    label = "phishing" if risk_score >= threshold else "safe"

    return {
        "url": cleaned,
        "label": label,
        "risk_score": round(risk_score, 4),
        "threshold": threshold,
        "model_name": MODEL_NAME,
        "model_source": MODEL_RUNTIME["source"],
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
    return jsonify(
        {
            "status": "ok",
            "model": MODEL_NAME,
            "model_source": MODEL_RUNTIME["source"],
            "threshold": MODEL_RUNTIME["threshold"],
            "sklearn_version": MODEL_RUNTIME["sklearn_version"],
            "feature_count": (
                len(MODEL_RUNTIME["feature_names"])
                if MODEL_RUNTIME["feature_names"]
                else None
            ),
            "model_error": MODEL_RUNTIME["error"],
        }
    )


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
        return jsonify({"error": "qr_decode_failed", "detai
