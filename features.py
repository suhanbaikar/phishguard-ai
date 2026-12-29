import math
import re
from urllib.parse import urlparse

SUSPICIOUS_TOKENS = {
    "login", "verify", "update", "secure", "account", "bank", "banking",
    "signin", "confirm", "password", "wallet", "kyc", "invoice", "auth",
    "free", "bonus", "prize", "claim", "otp", "suspend", "paypal"
}
RISKY_TLDS = {".tk", ".ml", ".ga", ".cf", ".gq", ".top", ".xyz", ".icu", ".zip", ".buzz", ".click"}

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)

def normalize_url(raw: str) -> str:
    u = (raw or "").strip()
    if not u:
        return ""
    return u if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u) else f"http://{u}"

def extract_features(raw_url: str):
    u = normalize_url(raw_url)
    p = urlparse(u)
    host = (p.hostname or "").lower()
    path = (p.path or "").lower()
    query = (p.query or "").lower()
    full = u.lower()
    tld = f".{host.rsplit('.', 1)[-1]}" if "." in host else ""
    found = sorted(set(re.findall(r"[a-z]{3,}", f"{host} {path} {query}")) & SUSPICIOUS_TOKENS)

    feats = {
        "url_len": len(full),
        "host_len": len(host),
        "path_len": len(path),
        "dots": full.count("."),
        "hyphens": host.count("-"),
        "at_count": full.count("@"),
        "query_len": len(query),
        "digits": sum(c.isdigit() for c in full),
        "is_https": int(p.scheme == "https"),
        "is_ip_host": int(bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host))),
        "is_punycode": int("xn--" in host),
        "risky_tld": int(tld in RISKY_TLDS),
        "suspicious_tokens": len(found),
        "host_entropy": round(shannon_entropy(host), 4),
        "subdomain_depth": max(0, len(host.split(".")) - 2) if host else 0,
    }

    reasons = []
    if feats["is_ip_host"]:
        reasons.append("Raw IP address host")
    if not feats["is_https"]:
        reasons.append("No HTTPS")
    if feats["risky_tld"]:
        reasons.append(f"Risky TLD ({tld})")
    if feats["at_count"]:
        reasons.append("Contains '@' symbol")
    if feats["is_punycode"]:
        reasons.append("Punycode domain")
    if found:
        reasons.append("Keywords: " + ", ".join(found[:4]))
    if feats["url_len"] > 75:
        reasons.append("Long URL")
    if feats["subdomain_depth"] >= 2:
        reasons.append("Deep subdomains")

    return feats, reasons
