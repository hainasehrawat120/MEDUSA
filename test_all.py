import os
import numpy as np
import re
import joblib
from urllib.parse import urlparse

MODELS_DIR = "models"

def header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

# ── 1. BEHAVIORAL AUTH ─────────────────────────────────────────
def test_behavioral():
    header("BEHAVIORAL AUTHENTICATION")
    paths = ["behavioral_isolation_forest.pkl", "behavioral_lstm.onnx", "behavioral_config.pkl"]
    for p in paths:
        if not os.path.exists(os.path.join(MODELS_DIR, p)):
            print(f"  SKIP: {p} not found"); return

    import onnxruntime as ort
    config = joblib.load(os.path.join(MODELS_DIR, "behavioral_config.pkl"))
    iso_data = joblib.load(os.path.join(MODELS_DIR, "behavioral_isolation_forest.pkl"))
    session = ort.InferenceSession(os.path.join(MODELS_DIR, "behavioral_lstm.onnx"))
    scaler, iso = iso_data['scaler'], iso_data['model']
    threshold, dim = config['threshold'], config['input_dim']

    scenarios = [
        ("Authorized User", np.random.normal(0.0, 0.5, (1, dim)).astype(np.float32)),
        ("Intruder",         np.random.normal(3.0, 2.0, (1, dim)).astype(np.float32)),
    ]
    for name, feats in scenarios:
        iso_pred = iso.predict(feats)[0]
        lstm_in = feats.reshape(1, 1, dim)
        lstm_out = session.run(None, {"keystroke_features": lstm_in})[0]
        mse = float(np.mean((lstm_in - lstm_out)**2))
        verdict = "INTRUDER" if (iso_pred == -1 or mse > threshold) else "AUTHENTIC"
        icon = "🚨" if verdict == "INTRUDER" else "✅"
        print(f"  {icon} {name:20s} | ISO: {'ANOMALY' if iso_pred==-1 else 'NORMAL':7s} | MSE: {mse:.4f} | {verdict}")

# ── 2. SCAM CLASSIFIER ────────────────────────────────────────
def test_scam():
    header("SCAM/SPAM CLASSIFIER (DistilBERT ONNX)")
    onnx_dir = os.path.join(MODELS_DIR, "scam_classifier")
    onnx_path = os.path.join(onnx_dir, "model_quantized.onnx")
    if not os.path.exists(onnx_path):
        onnx_path = os.path.join(onnx_dir, "model.onnx")
    if not os.path.exists(onnx_path):
        print(f"  SKIP: scam_classifier not found"); return

    import onnxruntime as ort
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(onnx_dir)
    session = ort.InferenceSession(onnx_path)

    tests = [
        ("Hey, dinner at 7pm tonight?", "SAFE"),
        ("URGENT: Your bank account compromised! Click to verify", "SCAM"),
        ("Congrats! You won Rs 50 lakh! Send Aadhaar to claim", "SCAM"),
        ("Your Amazon order has been shipped.", "SAFE"),
        ("Share OTP 482910 to complete KYC verification", "SCAM"),
    ]
    correct = 0
    for text, expected in tests:
        inp = tokenizer(text, return_tensors="np", padding="max_length", truncation=True, max_length=128)
        out = session.run(None, {"input_ids": inp["input_ids"].astype(np.int64), "attention_mask": inp["attention_mask"].astype(np.int64)})
        probs = np.exp(out[0]) / np.exp(out[0]).sum(axis=-1, keepdims=True)
        label = "SCAM" if np.argmax(probs) == 1 else "SAFE"
        conf = probs[0][np.argmax(probs)] * 100
        ok = label == expected; correct += ok
        print(f"  {'✅' if ok else '❌'} [{label:4s} {conf:5.1f}%] {text[:60]}")
    print(f"  Accuracy: {correct}/{len(tests)}")

# ── 3. TRANSACTION CLASSIFIER ─────────────────────────────────
def test_transaction():
    header("TRANSACTION CLASSIFIER")
    path = os.path.join(MODELS_DIR, "transaction_classifier.pkl")
    if not os.path.exists(path):
        print(f"  SKIP: transaction_classifier.pkl not found"); return

    data = joblib.load(path)
    clf, tfidf, le = data['model'], data['tfidf'], data['label_encoder']

    tests = [
        "PhonePe UPI payment to Swiggy | INR 500",
        "Salary credit from TCS Ltd | INR 85,000",
        "Wire transfer to offshore account | INR 5,00,000",
        "ATM withdrawal HDFC Pune | INR 10,000",
    ]
    for text in tests:
        vec = tfidf.transform([text])
        pred = clf.predict(vec)[0]
        label = le.inverse_transform([pred])[0]
        conf = clf.predict_proba(vec)[0][pred] * 100
        print(f"  [{label:20s} {conf:5.1f}%] {text[:55]}")

# ── 4. PHISHING URL DETECTOR ──────────────────────────────────
def test_phishing():
    header("PHISHING URL DETECTOR")
    path = os.path.join(MODELS_DIR, "phishing_url_detector.pkl")
    if not os.path.exists(path):
        print(f"  SKIP: phishing_url_detector.pkl not found"); return

    data = joblib.load(path)
    model, fnames = data['model'], data['feature_names']

    def feats(url):
        p = urlparse(str(url)); d = p.netloc or ''; pa = p.path or ''
        return {'url_length':len(url),'domain_length':len(d),'path_length':len(pa),
            'path_depth':pa.count('/'),'num_dots':url.count('.'),'num_hyphens':url.count('-'),
            'num_underscores':url.count('_'),'num_slashes':url.count('/'),'num_params':url.count('&')+url.count('?'),
            'num_digits':sum(c.isdigit() for c in url),'num_special':sum(not c.isalnum() for c in url),
            'has_https':int(p.scheme=='https'),'has_ip':int(bool(re.match(r'\d+\.\d+\.\d+\.\d+',d))),
            'has_at':int('@' in url),'digit_ratio':sum(c.isdigit() for c in url)/max(len(url),1),
            'has_suspicious_tld':int(any(t in d for t in ['.tk','.ml','.ga','.cf','.xyz','.top','.cfd'])),
            'subdomain_count':max(d.count('.')-1,0)}

    tests = [
        ("https://www.google.com", "SAFE"),
        ("http://secure-bank.tk/verify", "PHISH"),
        ("https://github.com/pytorch", "SAFE"),
        ("http://192.168.1.1/login.php", "PHISH"),
        ("http://free-prize.xyz/claim?id=999", "PHISH"),
    ]
    correct = 0
    for url, expected in tests:
        f = feats(url); vec = np.array([[f[n] for n in fnames]])
        pred = model.predict(vec)[0]; prob = model.predict_proba(vec)[0]
        label = "PHISH" if pred == 1 else "SAFE"; conf = prob[pred]*100
        ok = label == expected; correct += ok
        print(f"  {'✅' if ok else '❌'} [{label:5s} {conf:5.1f}%] {url[:55]}")
    print(f"  Accuracy: {correct}/{len(tests)}")

# ── RUN ALL ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🛡️  MEDUSA Edge-AI — Full Model Test Suite\n")
    test_behavioral()
    test_scam()
    test_transaction()
    test_phishing()
    print(f"\n{'='*60}")
    print("  All tests complete.")
    print(f"{'='*60}\n")
