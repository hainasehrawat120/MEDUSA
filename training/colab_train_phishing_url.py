# %% [markdown]
# # MEDUSA — Phishing URL Detector
# **Datasets**: verified_online.csv (PhishTank) + phpV5QYya.arff (phishing features)
# **Model**: RandomForest on URL features
# **Output**: phishing_url_detector.pkl

# %% — Install
!pip install -q scikit-learn joblib scipy liac-arff

# %% — Mount Drive
from google.colab import drive
drive.mount('/content/drive')
DATA_DIR = '/content/drive/MyDrive/medusa_data'

# %% — Load PhishTank URLs
import pandas as pd, numpy as np, os, re
from urllib.parse import urlparse

df_phish = pd.read_csv(os.path.join(DATA_DIR, 'verified_online.csv'))
print(f"PhishTank URLs: {len(df_phish)}")
print(df_phish.head(2))

# %% — URL Feature Extraction
def extract_url_features(url):
    """Extract numeric features from a URL for classification."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc or ''
        path = parsed.path or ''
        return {
            'url_length': len(url),
            'domain_length': len(domain),
            'path_length': len(path),
            'path_depth': path.count('/'),
            'num_dots': url.count('.'),
            'num_hyphens': url.count('-'),
            'num_underscores': url.count('_'),
            'num_slashes': url.count('/'),
            'num_params': url.count('&') + url.count('?'),
            'num_digits': sum(c.isdigit() for c in url),
            'num_special': sum(not c.isalnum() for c in url),
            'has_https': int(parsed.scheme == 'https'),
            'has_ip': int(bool(re.match(r'\d+\.\d+\.\d+\.\d+', domain))),
            'has_at': int('@' in url),
            'digit_ratio': sum(c.isdigit() for c in url) / max(len(url), 1),
            'has_suspicious_tld': int(any(tld in domain for tld in ['.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top', '.buzz', '.cfd'])),
            'subdomain_count': max(domain.count('.') - 1, 0),
        }
    except:
        return {k: 0 for k in ['url_length', 'domain_length', 'path_length', 'path_depth',
                                'num_dots', 'num_hyphens', 'num_underscores', 'num_slashes',
                                'num_params', 'num_digits', 'num_special', 'has_https',
                                'has_ip', 'has_at', 'digit_ratio', 'has_suspicious_tld', 'subdomain_count']}


# Extract features from phishing URLs
phish_features = pd.DataFrame([extract_url_features(url) for url in df_phish['url']])
phish_features['label'] = 1  # phishing

# Generate safe URLs (from known legit domains)
safe_domains = [
    'https://www.google.com/search?q=weather',
    'https://www.amazon.in/dp/B08N5WRWNW',
    'https://www.flipkart.com/mobiles/pr?sid=tyy',
    'https://mail.google.com/mail/u/0/#inbox',
    'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
    'https://github.com/pytorch/pytorch',
    'https://stackoverflow.com/questions/123456',
    'https://en.wikipedia.org/wiki/Machine_learning',
    'https://www.linkedin.com/in/username',
    'https://docs.python.org/3/library/os.html',
    'https://www.instagram.com/p/CxYz123/',
    'https://twitter.com/user/status/123456789',
    'https://www.microsoft.com/en-us/windows',
    'https://www.apple.com/iphone/',
    'https://www.netflix.com/browse',
    'https://www.paytm.com/payments',
    'https://www.hdfc.com/personal/savings-accounts',
    'https://www.sbi.co.in/web/personal-banking',
    'https://www.irctc.co.in/nget/train-search',
    'https://www.zomato.com/mumbai/restaurants',
] * 500  # Duplicate to balance dataset

# Add random variations
import random
safe_urls_expanded = []
for url in safe_domains:
    safe_urls_expanded.append(url)
    parsed = urlparse(url)
    safe_urls_expanded.append(f"{parsed.scheme}://{parsed.netloc}/page/{random.randint(1,9999)}")

safe_features = pd.DataFrame([extract_url_features(url) for url in safe_urls_expanded])
safe_features['label'] = 0  # safe

# Combine
df_all = pd.concat([phish_features, safe_features], ignore_index=True)
df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"\nTotal samples: {len(df_all)}")
print(f"Label dist:\n{df_all['label'].value_counts()}")

# %% — Train RandomForest
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

feature_names = [c for c in df_all.columns if c != 'label']
X = df_all[feature_names].values
y = df_all['label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)

# %% — Evaluate
y_pred = rf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=['safe', 'phishing']))

# Feature importance
importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
print(f"\nTop features:\n{importances.head(10)}")

# %% — Test with URLs
test_urls = [
    "https://www.google.com",
    "http://192.168.1.1/login.php?user=admin",
    "https://secure-bankofamerica.tk/verify-account",
    "https://www.amazon.in/dp/B08N5WRWNW",
    "http://free-iphone-winner.xyz/claim?id=99999",
]
for url in test_urls:
    feats = extract_url_features(url)
    vec = np.array([[feats[f] for f in feature_names]])
    pred = rf.predict(vec)[0]
    prob = rf.predict_proba(vec)[0]
    label = 'PHISHING' if pred == 1 else 'SAFE'
    conf = prob[pred] * 100
    print(f"[{label} {conf:.0f}%] {url[:70]}")

# %% — Export
SAVE_DIR = '/content/drive/MyDrive/medusa_models'
os.makedirs(SAVE_DIR, exist_ok=True)
joblib.dump({
    'model': rf,
    'feature_names': feature_names,
    'extract_url_features': extract_url_features,  # save function reference
}, os.path.join(SAVE_DIR, 'phishing_url_detector.pkl'))

# Also save the feature extraction function as source
with open(os.path.join(SAVE_DIR, 'url_feature_extractor.py'), 'w') as f:
    import inspect
    f.write(inspect.getsource(extract_url_features))

print(f"Saved: {SAVE_DIR}/phishing_url_detector.pkl")
