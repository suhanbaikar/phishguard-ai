from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BUNDLE_PATH = Path("phishing_bundle_v1.joblib")


def _build_fallback_bundle():
    from features import extract_features

    safe_urls = [f"https://www.example{i}.org/docs" for i in range(1, 30)]
    phish_urls = [f"http://login-verify-{i}.tk/auth" for i in range(1, 30)]
    rows = [(extract_features(u), 0) for u in safe_urls] + [
        (extract_features(u), 1) for u in phish_urls
    ]
    X = pd.DataFrame([r[0] for r in rows])
    y = np.array([r[1] for r in rows])

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)

    return {
        "model": clf,
        "feature_names": list(X.columns),
        "threshold": 0.5,
        "model_name": "Random Forest (fallback)",
    }


try:
    BUNDLE = joblib.load(BUNDLE_PATH)
except Exception as exc:
    print(f"[WARN] Failed to load {BUNDLE_PATH}: {exc}. Using runtime fallback.")
    BUNDLE = _build_fallback_bundle()
