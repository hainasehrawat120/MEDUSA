# %% [markdown]
# # MEDUSA — Financial Transaction Classifier
# **Dataset**: financial_transaction_train/test.csv
# **Model**: TF-IDF + Logistic Regression
# **Output**: transaction_classifier.pkl

# %% — Install
!pip install -q scikit-learn joblib

# %% — Mount Drive
from google.colab import drive
drive.mount('/content/drive')
DATA_DIR = '/content/drive/MyDrive/medusa_data'

# %% — Load Data
import pandas as pd, numpy as np, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

train_df = pd.read_csv(os.path.join(DATA_DIR, 'financial_transaction_train.csv'))
test_df = pd.read_csv(os.path.join(DATA_DIR, 'financial_transaction_test.csv'))
print(f"Train: {train_df.shape}, Test: {test_df.shape}")
print(f"Labels:\n{train_df['Label'].value_counts()}")

# %% — Train
le = LabelEncoder()
train_df['label_enc'] = le.fit_transform(train_df['Label'])
test_df['label_enc'] = le.transform(test_df['Label'])

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english', min_df=2)
X_train = tfidf.fit_transform(train_df['Transaction_Text'])
X_test = tfidf.transform(test_df['Transaction_Text'])

clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', solver='lbfgs', multi_class='multinomial', n_jobs=-1)
clf.fit(X_train, train_df['label_enc'])

# %% — Evaluate
y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(test_df['label_enc'], y_pred):.4f}")
print(classification_report(test_df['label_enc'], y_pred, target_names=le.classes_))

# %% — Test samples
samples = [
    "PhonePe UPI payment to Swiggy | Amount: INR 500",
    "Wire transfer to offshore account | Amount: INR 5,00,000",
    "Amazon purchase | Ref:abc123 | Amount: INR 2,999",
]
for text in samples:
    vec = tfidf.transform([text])
    pred = clf.predict(vec)[0]
    label = le.inverse_transform([pred])[0]
    conf = clf.predict_proba(vec)[0][pred] * 100
    print(f"[{label} {conf:.0f}%] {text[:70]}")

# %% — Export
SAVE_DIR = '/content/drive/MyDrive/medusa_models'
os.makedirs(SAVE_DIR, exist_ok=True)
joblib.dump({'model': clf, 'tfidf': tfidf, 'label_encoder': le, 'classes': list(le.classes_)},
            os.path.join(SAVE_DIR, 'transaction_classifier.pkl'))
print(f"Saved: {SAVE_DIR}/transaction_classifier.pkl")
