import os
import joblib
import numpy as np
import re
from urllib.parse import urlparse

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "phishing_url_detector.pkl")

def extract_url_features(url):
    try:
        parsed = urlparse(str(url))
        domain = parsed.netloc or ''
        path = parsed.path or ''
        return {
            'url_length': len(str(url)),
            'domain_length': len(domain),
            'path_length': len(path),
            'path_depth': path.count('/'),
            'num_dots': str(url).count('.'),
            'num_hyphens': str(url).count('-'),
            'num_underscores': str(url).count('_'),
            'num_slashes': str(url).count('/'),
            'num_params': str(url).count('&') + str(url).count('?'),
            'num_digits': sum(c.isdigit() for c in str(url)),
            'num_special': sum(not c.isalnum() for c in str(url)),
            'has_https': int(parsed.scheme == 'https'),
            'has_ip': int(bool(re.match(r'\d+\.\d+\.\d+\.\d+', domain))),
            'has_at': int('@' in str(url)),
            'digit_ratio': sum(c.isdigit() for c in str(url)) / max(len(str(url)), 1),
            'has_suspicious_tld': int(any(t in domain for t in ['.tk','.ml','.ga','.cf','.gq','.xyz','.top','.cfd'])),
            'subdomain_count': max(domain.count('.') - 1, 0),
        }
    except Exception:
        return None

def test_phishing():
    print("=== MEDUSA Phishing URL Detector Test ===\n")

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Download phishing_url_detector.pkl from Google Drive into medusa/models/")
        return

    data = joblib.load(MODEL_PATH)
    model = data['model']
    feature_names = data['feature_names']

    test_urls = [
        # Safe URLs
        ("https://www.google.com/search?q=python", "SAFE"),
        ("https://www.amazon.in/dp/B08N5WRWNW", "SAFE"),
        ("https://github.com/pytorch/pytorch", "SAFE"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "SAFE"),
        ("https://docs.python.org/3/library/os.html", "SAFE"),
        # Phishing URLs
        ("http://192.168.1.1/login.php?user=admin&pass=123", "PHISH"),
        ("http://secure-bankofamerica.tk/verify-account", "PHISH"),
        ("http://free-iphone-winner.xyz/claim?id=99999&ref=abc", "PHISH"),
        ("http://paypal-secure-login.ml/update?token=xyz123", "PHISH"),
        ("http://45.33.21.100/sbi-netbanking/login.php", "PHISH"),
        ("http://amazon-prize.cfd/winner?uid=88812&claim=true", "PHISH"),
        ("http://hdfc-kyc-update.ga/verify-aadhaar?ref=urgent", "PHISH"),
    ]

    correct = 0
    total = len(test_urls)

    for url, expected in test_urls:
        feats = extract_url_features(url)
        vec = np.array([[feats[f] for f in feature_names]])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        label = "PHISH" if pred == 1 else "SAFE"
        conf = prob[pred] * 100

        match = "✅" if label == expected else "❌"
        if label == expected:
            correct += 1

        print(f"  {match} [{label:5s} {conf:5.1f}%] {url[:65]}")

    print(f"\nAccuracy: {correct}/{total} ({correct/total*100:.0f}%)")

if __name__ == "__main__":
    test_phishing()
