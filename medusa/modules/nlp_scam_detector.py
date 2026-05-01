"""
MEDUSA — NLP Scam & Phishing Detector
Classifies text messages as safe or a scam type using local ML.

Strategy:
  1. Rule/keyword engine (fast, zero dependencies, runs first)
  2. DistilBERT ONNX model (if available on device)
  3. Fallback to HuggingFace pipeline (downloads on first use)

All inference is local — no text is sent to external servers.
"""

import re
import os
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from enum import Enum
from pathlib import Path


# ─── Labels ───────────────────────────────────────────────────────────────────

class ScamLabel(Enum):
    SAFE              = "safe"
    PHISHING          = "phishing"
    URGENCY_SCAM      = "urgency_scam"
    OTP_REQUEST       = "otp_request"
    IMPERSONATION     = "impersonation"
    LOTTERY_FRAUD     = "lottery_fraud"
    VISHING           = "vishing"          # Voice-based phishing
    TECH_SUPPORT_SCAM = "tech_support_scam"
    ROMANCE_SCAM      = "romance_scam"
    KYC_FRAUD         = "kyc_fraud"


SCAM_DESCRIPTIONS = {
    ScamLabel.SAFE:              "No threat detected",
    ScamLabel.PHISHING:          "Phishing: Fake link or credential harvesting attempt",
    ScamLabel.URGENCY_SCAM:      "Urgency scam: Pressure tactics to force quick action",
    ScamLabel.OTP_REQUEST:       "OTP fraud: Asking for one-time password",
    ScamLabel.IMPERSONATION:     "Impersonation: Fake bank, government, or authority",
    ScamLabel.LOTTERY_FRAUD:     "Lottery/prize fraud: Fake prize or reward claim",
    ScamLabel.VISHING:           "Vishing: Phone-based social engineering",
    ScamLabel.TECH_SUPPORT_SCAM: "Tech support scam: Fake virus/hack alerts",
    ScamLabel.ROMANCE_SCAM:      "Romance scam: Emotional manipulation for money",
    ScamLabel.KYC_FRAUD:         "KYC fraud: Fake KYC verification to steal data",
}

RISK_SCORE_MAP = {
    ScamLabel.SAFE:              0.0,
    ScamLabel.OTP_REQUEST:       0.95,
    ScamLabel.PHISHING:          0.90,
    ScamLabel.IMPERSONATION:     0.88,
    ScamLabel.KYC_FRAUD:         0.87,
    ScamLabel.TECH_SUPPORT_SCAM: 0.85,
    ScamLabel.URGENCY_SCAM:      0.80,
    ScamLabel.LOTTERY_FRAUD:     0.78,
    ScamLabel.VISHING:           0.75,
    ScamLabel.ROMANCE_SCAM:      0.70,
}


# ─── Result ───────────────────────────────────────────────────────────────────

@dataclass
class ScamDetectionResult:
    text:          str
    label:         ScamLabel
    confidence:    float           # 0.0 – 1.0
    risk_score:    float           # 0.0 – 1.0
    triggered_rules: List[str]     # Which rules fired
    description:   str
    is_scam:       bool

    def __str__(self):
        icon = "🚨" if self.is_scam else "✅"
        return (
            f"{icon} [{self.label.value.upper()}] "
            f"Confidence: {self.confidence:.0%} | "
            f"Risk: {self.risk_score:.0%}\n"
            f"   {self.description}"
        )


# ─── Rule Engine ──────────────────────────────────────────────────────────────

# High-signal keyword patterns per scam type
SCAM_RULES: Dict[ScamLabel, List[str]] = {

    ScamLabel.OTP_REQUEST: [
        r"\botp\b",
        r"\bone.?time.?password\b",
        r"share.*otp",
        r"send.*otp",
        r"enter.*otp",
        r"verify.*otp",
        r"otp.*expire",
        r"do not share.*otp",       # Ironic — scammers copy this phrasing
        r"otp.*(\d{4,8})",
    ],

    ScamLabel.PHISHING: [
        r"click here.{0,30}(verify|confirm|update|login)",
        r"your account.{0,20}(suspended|blocked|limited|deactivated)",
        r"verify your (account|identity|payment|email|phone)",
        r"https?://bit\.ly|https?://tinyurl|https?://goo\.gl",
        r"unusual (activity|login|sign.?in)",
        r"update (payment|billing|card|kyc|aadhaar|pan)",
        r"your (session|account).{0,20}expired",
        r"log ?in immediately",
    ],

    ScamLabel.URGENCY_SCAM: [
        r"urgent(ly)?",
        r"immediately",
        r"within (24|48|72|12|6|2|1) hours?",
        r"act (now|fast|quickly|immediately)",
        r"expire(s)? (soon|today|now|in \d)",
        r"last chance",
        r"final (notice|warning|reminder)",
        r"do not (delay|ignore|miss)",
        r"time.?sensitive",
        r"respond (now|asap|immediately)",
    ],

    ScamLabel.IMPERSONATION: [
        r"\b(rbi|reserve bank of india)\b",
        r"\b(irdai|sebi|nsdl|cdsl)\b",
        r"\b(income tax|it department)\b",
        r"\b(uidai|aadhaar authority)\b",
        r"\b(trai|department of telecom)\b",
        r"\bprime minister.{0,15}office\b",
        r"\b(cbi|enforcement directorate|ed)\b",
        r"\b(sbi|hdfc|icici|axis).{0,20}(official|bank) ?team\b",
        r"this is.{0,15}(officer|from|agent)",
    ],

    ScamLabel.LOTTERY_FRAUD: [
        r"you (have|'ve) won",
        r"congratulations.{0,40}(won|prize|reward|winner)",
        r"lucky (winner|draw|number)",
        r"claim (your|the) prize",
        r"₹\s?\d+(\.\d+)?\s?(lakh|crore|thousand).{0,30}(prize|reward|won)",
        r"selected (for|as).{0,20}(winner|reward)",
        r"lottery (winner|result|draw)",
        r"free (iphone|gift|voucher|reward).{0,30}(claim|win|receive)",
    ],

    ScamLabel.KYC_FRAUD: [
        r"kyc.{0,30}(update|complete|verify|pending|expire)",
        r"your.{0,20}kyc.{0,20}(failed|incomplete|outdated)",
        r"update (aadhaar|pan|bank).{0,30}(kyc|details|information)",
        r"kyc.{0,20}(link|portal|website)",
        r"re.?kyc",
    ],

    ScamLabel.TECH_SUPPORT_SCAM: [
        r"(your|the) (computer|device|phone|laptop).{0,20}(hacked|infected|virus|malware)",
        r"call (immediately|now|toll.?free).{0,30}(support|helpdesk|engineer)",
        r"microsoft.{0,20}(support|error|alert|warning)",
        r"virus (detected|found|alert)",
        r"your.{0,20}(ip|device).{0,20}(compromised|traced|flagged)",
        r"download.{0,30}(remote|anydesk|teamviewer)",
        r"allow (remote|screen).{0,20}access",
    ],

    ScamLabel.ROMANCE_SCAM: [
        r"(stranded|stuck|emergency).{0,40}(money|funds|help|loan)",
        r"i (love|miss|need) you.{0,30}(money|send|transfer)",
        r"military (deployed|overseas).{0,30}(money|gift|package)",
        r"customs.{0,30}(package|gift|release).{0,20}(fee|pay|transfer)",
        r"once.{0,20}meet.{0,20}(send|transfer|money)",
    ],

    ScamLabel.VISHING: [
        r"(got|received).{0,20}call.{0,20}(bank|officer|rbi|police)",
        r"officer.{0,20}(arrest|warrant|case|complaint)",
        r"don'?t (hang up|cut the call|disconnect)",
        r"(speak|talk).{0,20}(senior|supervisor|officer)",
        r"your (number|account|name|aadhaar).{0,20}(involved|used|flagged)",
    ],
}


class RuleEngine:
    """Fast keyword/regex rule engine. First line of scam detection."""

    def __init__(self):
        self._compiled: Dict[ScamLabel, List[re.Pattern]] = {}
        for label, patterns in SCAM_RULES.items():
            self._compiled[label] = [
                re.compile(p, re.IGNORECASE | re.DOTALL)
                for p in patterns
            ]

    def classify(self, text: str) -> Tuple[ScamLabel, float, List[str]]:
        """
        Returns (label, confidence, triggered_rules).
        Uses weighted voting across all rule categories.
        """
        scores: Dict[ScamLabel, int] = {}
        triggered: List[str] = []

        for label, patterns in self._compiled.items():
            for pattern in patterns:
                if pattern.search(text):
                    scores[label] = scores.get(label, 0) + 1
                    triggered.append(f"{label.value}:{pattern.pattern[:40]}")

        if not scores:
            return ScamLabel.SAFE, 1.0, []

        # Weighted by rule count
        best_label = max(scores, key=lambda l: scores[l])
        total_rules = sum(scores.values())
        # Confidence: more matching rules across all categories → higher confidence
        confidence = min(0.50 + total_rules * 0.12, 0.97)
        return best_label, confidence, triggered


# ─── ONNX Model Wrapper ───────────────────────────────────────────────────────

class ONNXScamClassifier:
    """
    Loads and runs a fine-tuned DistilBERT ONNX model locally.
    Falls back gracefully if model not present.
    """

    LABEL_MAP = [
        ScamLabel.SAFE, ScamLabel.PHISHING, ScamLabel.URGENCY_SCAM,
        ScamLabel.OTP_REQUEST, ScamLabel.IMPERSONATION, ScamLabel.LOTTERY_FRAUD,
        ScamLabel.KYC_FRAUD, ScamLabel.TECH_SUPPORT_SCAM,
    ]

    def __init__(self, model_path: str):
        self._session = None
        self._tokenizer = None
        self._available = False
        self._load(model_path)

    def _load(self, model_path: str):
        if not Path(model_path).exists():
            return

        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                model_path,
                sess_options=opts,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )

            from transformers import DistilBertTokenizerFast
            self._tokenizer = DistilBertTokenizerFast.from_pretrained(
                "distilbert-base-uncased"
            )
            self._available = True
            print("✅ ONNX scam classifier loaded from:", model_path)
        except Exception as e:
            print(f"⚠️  ONNX model unavailable: {e}")

    @property
    def available(self) -> bool:
        return self._available

    def predict(self, text: str) -> Tuple[ScamLabel, float]:
        """Run ONNX inference. Returns (label, confidence)."""
        import numpy as np
        tokens = self._tokenizer(
            text[:512],
            return_tensors="np",
            truncation=True,
            max_length=128,
            padding="max_length",
        )
        inputs = {
            "input_ids":      tokens["input_ids"].astype(np.int64),
            "attention_mask": tokens["attention_mask"].astype(np.int64),
        }
        logits = self._session.run(None, inputs)[0][0]

        # Softmax
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        idx = int(probs.argmax())

        label = self.LABEL_MAP[idx] if idx < len(self.LABEL_MAP) else ScamLabel.SAFE
        return label, float(probs[idx])


# ─── HuggingFace Fallback ─────────────────────────────────────────────────────

class HFScamClassifier:
    """
    Fallback using HuggingFace zero-shot classification.
    Downloads on first run (~250MB). Works offline after that.
    """

    CANDIDATE_LABELS = [
        "account security alert",
        "prize lottery winner",
        "otp verification request",
        "urgent government notice",
        "bank impersonation scam",
        "normal safe message",
    ]

    LABEL_SCAM_MAP = {
        "account security alert":    ScamLabel.PHISHING,
        "prize lottery winner":      ScamLabel.LOTTERY_FRAUD,
        "otp verification request":  ScamLabel.OTP_REQUEST,
        "urgent government notice":  ScamLabel.IMPERSONATION,
        "bank impersonation scam":   ScamLabel.IMPERSONATION,
        "normal safe message":       ScamLabel.SAFE,
    }

    def __init__(self):
        self._pipe = None
        self._available = False

    def load(self):
        try:
            from transformers import pipeline
            self._pipe = pipeline(
                "zero-shot-classification",
                model="typeform/distilbert-base-uncased-mnli",
                device=-1,  # CPU only (use 0 for GPU)
            )
            self._available = True
            print("✅ HuggingFace fallback classifier ready.")
        except Exception as e:
            print(f"⚠️  HF classifier unavailable: {e}")

    @property
    def available(self) -> bool:
        return self._available

    def predict(self, text: str) -> Tuple[ScamLabel, float]:
        result = self._pipe(text[:512], candidate_labels=self.CANDIDATE_LABELS)
        top_label = result["labels"][0]
        confidence = result["scores"][0]
        scam_label = self.LABEL_SCAM_MAP.get(top_label, ScamLabel.SAFE)
        return scam_label, confidence


# ─── Main Detector ────────────────────────────────────────────────────────────

class ScamDetector:
    """
    MEDUSA Scam Detection Engine.
    
    Inference chain (fastest → most accurate):
      1. Rule engine   (always runs, <1ms)
      2. ONNX model    (if model file exists, ~5-20ms on Jetson)
      3. HF fallback   (if ONNX unavailable, ~100-500ms)
    
    Final decision is a weighted ensemble of available signals.
    """

    CONFIDENCE_THRESHOLD = 0.70

    def __init__(
        self,
        onnx_model_path: str = "medusa/models/scam_classifier.onnx",
        use_hf_fallback: bool = True,
    ):
        print("🔄 Initializing MEDUSA Scam Detector...")
        self._rules   = RuleEngine()
        self._onnx    = ONNXScamClassifier(onnx_model_path)
        self._hf      = HFScamClassifier() if use_hf_fallback else None

        if not self._onnx.available and use_hf_fallback and self._hf:
            print("🔄 ONNX model not found — loading HuggingFace fallback...")
            self._hf.load()

    def detect(self, text: str) -> ScamDetectionResult:
        """
        Analyze text for scam/phishing patterns.
        Returns detailed ScamDetectionResult.
        """
        text = text.strip()
        if not text:
            return self._safe_result(text, [], 1.0)

        # Step 1: Rule engine (always)
        rule_label, rule_conf, triggered = self._rules.classify(text)

        # Step 2: ONNX model (if available)
        ml_label, ml_conf = None, 0.0
        if self._onnx.available:
            ml_label, ml_conf = self._onnx.predict(text)

        # Step 3: HF Fallback (only if no ONNX)
        elif self._hf and self._hf.available:
            ml_label, ml_conf = self._hf.predict(text)

        # ── Ensemble Decision ─────────────────────────────────────────────────

        if ml_label is not None:
            # Weight: ML model (60%) + Rule engine (40%)
            if ml_label == rule_label:
                final_label = ml_label
                final_conf  = ml_conf * 0.6 + rule_conf * 0.4
            elif ml_conf > 0.85:
                final_label, final_conf = ml_label, ml_conf
            elif rule_conf > 0.80:
                final_label, final_conf = rule_label, rule_conf
            else:
                final_label = rule_label if rule_conf > ml_conf else ml_label
                final_conf  = max(rule_conf, ml_conf) * 0.85
        else:
            final_label, final_conf = rule_label, rule_conf

        risk_score = RISK_SCORE_MAP.get(final_label, 0.5) * final_conf

        return ScamDetectionResult(
            text           = text[:200] + ("..." if len(text) > 200 else ""),
            label          = final_label,
            confidence     = final_conf,
            risk_score     = risk_score,
            triggered_rules = triggered,
            description    = SCAM_DESCRIPTIONS.get(final_label, "Unknown"),
            is_scam        = final_label != ScamLabel.SAFE
                             and final_conf >= self.CONFIDENCE_THRESHOLD,
        )

    def _safe_result(self, text: str, rules: List[str], conf: float) -> ScamDetectionResult:
        return ScamDetectionResult(
            text=text, label=ScamLabel.SAFE, confidence=conf,
            risk_score=0.0, triggered_rules=rules,
            description=SCAM_DESCRIPTIONS[ScamLabel.SAFE], is_scam=False,
        )

    def batch_detect(self, messages: List[str]) -> List[ScamDetectionResult]:
        return [self.detect(msg) for msg in messages]


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()

    console.print(Panel.fit(
        "[bold red]MEDUSA Scam Detector — Self Test[/bold red]\n"
        "[dim]Rule engine only (no ONNX model needed for this test)[/dim]",
        border_style="red"
    ))

    test_messages = [
        "Your SBI account has been blocked. Click here to verify: http://bit.ly/sbi-verify",
        "URGENT: Share your OTP immediately to unblock your account!",
        "Dear customer, you have won ₹25 lakh in RBI Lucky Draw. Claim now!",
        "Your KYC is incomplete. Update now or your account will be suspended within 24 hours.",
        "Hello, I'm officer from CBI. Your Aadhaar is involved in money laundering case. Don't hang up.",
        "Dear Ankita, your HDFC account shows unusual activity. Call 1800-XXX-XXXX immediately.",
        "Your device has been hacked! Call our toll-free Microsoft support helpdesk immediately.",
        "Meeting at 3pm tomorrow. Can you bring the project files?",
        "Your Amazon order #405-2847593 has been shipped. Expected delivery: Monday.",
        "Hi, are you free for lunch? Let's catch up this week!",
    ]

    table = Table(title="Scam Detection Results", show_lines=True)
    table.add_column("Message", style="dim", max_width=45)
    table.add_column("Label", style="bold")
    table.add_column("Confidence", justify="center")
    table.add_column("Risk", justify="center")
    table.add_column("Scam?", justify="center")

    detector = ScamDetector(use_hf_fallback=False)  # Rule-only for quick test

    for msg in test_messages:
        result = detector.detect(msg)
        label_color = "red" if result.is_scam else "green"
        table.add_row(
            msg[:45] + ("…" if len(msg) > 45 else ""),
            f"[{label_color}]{result.label.value}[/{label_color}]",
            f"{result.confidence:.0%}",
            f"{result.risk_score:.2f}",
            "🚨 YES" if result.is_scam else "✅ NO",
        )

    console.print(table)
