import re
from typing import List
from dataclasses import dataclass

@dataclass
class ScreenFraudResult:
    is_risky: bool
    risk_score: float
    findings: List[str]
    description: str

class ScreenFraudDetector:
    """Detects dangerous screen contents based on OCR text (OTPs, banking, remote sessions)."""
    
    def __init__(self):
        # High risk patterns indicative of screen sharing fraud or personal data exposure
        self.risk_patterns = {
            "otp_visible": re.compile(r'\b(one time password|otp is|code is|do not share this)\b\s*:?\s*[0-9]{4,8}', re.IGNORECASE),
            "remote_session": re.compile(r'\b(anydesk|teamviewer|rustdesk|zoom meeting|screen sharing)\b', re.IGNORECASE),
            "banking_app": re.compile(r'\b(yono sbi|hdfc bank|icici|axis mobile|gpay|google pay|phonepe|paytm)\b', re.IGNORECASE),
            "money_transfer": re.compile(r'\b(send money to|pay \u20b9|pay rs\.?|transfer amount)\b', re.IGNORECASE)
        }
    
    def analyze_text(self, text: str) -> ScreenFraudResult:
        if not text:
            return ScreenFraudResult(False, 0.0, [], "No text detected.")
            
        findings = []
        risk_score = 0.0
        
        # We only look at lower-cased version to save time for multiple passes
        text_lower = text.lower()
        
        for category, pattern in self.risk_patterns.items():
            matches = pattern.findall(text_lower)
            if matches:
                findings.append(category)
                if category == "remote_session":
                    risk_score += 0.6  # Dangerous context
                elif category == "otp_visible":
                    risk_score += 0.8  # Critical if caught on screen
                elif category == "money_transfer":
                    risk_score += 0.5
                elif category == "banking_app":
                    risk_score += 0.4
                    
        # Cap score at 1.0
        risk_score = min(1.0, risk_score)
        
        # A combination of remote_session + banking_app or remote_session + money_transfer
        # is the classic scam screen sharing scenario.
        is_risky = risk_score >= 0.75  
        
        description = "Screen safe."
        if is_risky:
            description = "High risk screen sharing or banking session active."
            
        return ScreenFraudResult(is_risky=is_risky, risk_score=risk_score, findings=findings, description=description)
