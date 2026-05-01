import os
import re
import joblib
import logging
from urllib.parse import urlparse
import numpy as np

logger = logging.getLogger(__name__)

class URLPhishingDetector:
    """
    Analyzes URLs extracted from text or clipboard and uses a Random Forest
    model to classify them as SAFE or PHISHING.
    """
    def __init__(self, model_path="medusa/models/phishing_url_detector.pkl"):
        self.model_path = model_path
        self.model = None
        self.feature_names = []
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            logger.warning(f"URL Phishing model not found at {self.model_path}")
            return
            
        try:
            data = joblib.load(self.model_path)
            self.model = data['model']
            self.feature_names = data['feature_names']
            logger.info("URL Phishing model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load URL Phishing model: {e}")

    def extract_features(self, url: str) -> dict:
        """Extract identical features as used during training."""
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
                'has_suspicious_tld': int(any(t in domain for t in ['.tk','.ml','.ga','.cf','.gq','.xyz','.top','.cfd'])),
                'subdomain_count': max(domain.count('.') - 1, 0),
            }
        except Exception:
            return {k: 0 for k in self.feature_names}

    def detect_urls_in_text(self, text: str) -> list:
        """Finds all URLs in a string of text."""
        # Simple regex for finding URLs
        url_pattern = r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+'
        return re.findall(url_pattern, text)

    def analyze(self, text: str) -> dict:
        """
        Extracts URLs from text and classifies them.
        Returns a dict mapping each URL to (is_phishing, confidence_score).
        """
        urls = self.detect_urls_in_text(text)
        results = {}
        
        if not urls or self.model is None:
            return results
            
        for url in urls:
            feats = self.extract_features(url)
            # Ensure features are in the exact same order as training
            vec = np.array([[feats.get(f, 0) for f in self.feature_names]])
            
            pred = self.model.predict(vec)[0]
            prob = self.model.predict_proba(vec)[0]
            
            is_phishing = bool(pred == 1)
            confidence = float(prob[pred])
            
            results[url] = {
                "is_phishing": is_phishing,
                "confidence": confidence,
                "risk_score": confidence if is_phishing else 0.0
            }
            
        return results
