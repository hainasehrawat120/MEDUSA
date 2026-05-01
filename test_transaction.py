import os
import joblib

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "transaction_classifier.pkl")

def test_transaction():
    print("=== MEDUSA Transaction Classifier Test ===\n")

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Download transaction_classifier.pkl from Google Drive into medusa/models/")
        return

    data = joblib.load(MODEL_PATH)
    clf = data['model']
    tfidf = data['tfidf']
    le = data['label_encoder']

    print(f"Classes: {list(le.classes_)}\n")

    test_texts = [
        "PhonePe UPI payment to Swiggy | Amount: INR 500",
        "Wire transfer to offshore account | Amount: INR 5,00,000",
        "Amazon purchase | Ref:abc123 | Amount: INR 2,999",
        "Salary credit from TCS Ltd | Amount: INR 85,000",
        "Bitcoin exchange deposit | Ref:xyz | Amount: INR 10,00,000",
        "ATM cash withdrawal at HDFC Bank Pune | INR 10,000",
        "Google Pay refund for cancelled order | INR 1,200",
        "Insurance premium payment to LIC | INR 15,000",
        "Rent payment via NEFT to landlord | INR 25,000",
        "International wire to Cayman Islands | USD 50,000",
    ]

    for text in test_texts:
        vec = tfidf.transform([text])
        pred = clf.predict(vec)[0]
        prob = clf.predict_proba(vec)[0]
        label = le.inverse_transform([pred])[0]
        conf = prob[pred] * 100
        print(f"  [{label:20s} {conf:5.1f}%] {text[:65]}")

if __name__ == "__main__":
    test_transaction()
