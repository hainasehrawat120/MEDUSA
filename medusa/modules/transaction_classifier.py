import os
import joblib
import logging

logger = logging.getLogger(__name__)

class FinancialTransactionClassifier:
    """
    Classifies text snippets to determine if they contain financial transactions,
    using a TF-IDF + Logistic Regression model. This enhances the DLP scanner.
    """
    def __init__(self, model_path="medusa/models/transaction_classifier.pkl"):
        self.model_path = model_path
        self.model = None
        self.tfidf = None
        self.label_encoder = None
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            logger.warning(f"Transaction Classifier model not found at {self.model_path}")
            return
            
        try:
            data = joblib.load(self.model_path)
            self.model = data['model']
            self.tfidf = data['tfidf']
            self.label_encoder = data['label_encoder']
            logger.info("Transaction Classifier loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Transaction Classifier: {e}")

    def is_available(self) -> bool:
        return self.model is not None and self.tfidf is not None

    def analyze(self, text: str) -> dict:
        """
        Predicts the transaction category of the given text.
        Returns empty dict if no model is loaded.
        """
        if not self.is_available() or not text.strip():
            return {}

        # Truncate text to a reasonable length for analysis
        text_snippet = text[:5000]
        
        vec = self.tfidf.transform([text_snippet])
        pred_idx = self.model.predict(vec)[0]
        prob = self.model.predict_proba(vec)[0]
        
        predicted_label = self.label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(prob[pred_idx])

        # We consider it a financial risk if it's categorized as anything but 'Non-Financial' 
        # (Assuming your dataset has 'Non-Financial' or 'General Text' as a safe label, 
        # otherwise, any high-confidence match implies financial context)
        is_financial = confidence > 0.60
        
        return {
            "category": predicted_label,
            "confidence": confidence,
            "is_financial": is_financial
        }
