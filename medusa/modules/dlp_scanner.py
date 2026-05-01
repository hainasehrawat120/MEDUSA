"""
MEDUSA — DLP Scanner Module
Detects sensitive Indian PII before files are shared or uploaded.
Runs 100% locally — no data sent to cloud.

Detects: Aadhaar, PAN, Phone, UPI, IFSC, Bank Account, Email, Address
"""

import re
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from enum import Enum

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False


# ─── PII Types ────────────────────────────────────────────────────────────────

class PIIType(Enum):
    AADHAAR      = "aadhaar"
    PAN          = "pan"
    PHONE        = "phone"
    UPI          = "upi"
    IFSC         = "ifsc"
    BANK_ACCOUNT = "bank_account"
    EMAIL        = "email"
    CREDIT_CARD  = "credit_card"
    PASSPORT     = "passport"
    PERSON_NAME  = "person_name"   # via spaCy NER
    ADDRESS      = "address"       # via spaCy NER


RISK_LEVEL = {
    PIIType.AADHAAR:      "CRITICAL",
    PIIType.PAN:          "CRITICAL",
    PIIType.CREDIT_CARD:  "CRITICAL",
    PIIType.BANK_ACCOUNT: "HIGH",
    PIIType.PASSPORT:     "HIGH",
    PIIType.IFSC:         "HIGH",
    PIIType.UPI:          "MEDIUM",
    PIIType.PHONE:        "MEDIUM",
    PIIType.EMAIL:        "LOW",
    PIIType.PERSON_NAME:  "LOW",
    PIIType.ADDRESS:      "LOW",
}


# ─── Regex Patterns ───────────────────────────────────────────────────────────

PII_PATTERNS: Dict[PIIType, List[str]] = {

    PIIType.AADHAAR: [
        # Standard 12-digit Aadhaar (with or without spaces)
        r"\b[2-9]{1}[0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b",
        # Masked Aadhaar (XXXX XXXX 1234)
        r"\bXXXX\s?XXXX\s?[0-9]{4}\b",
    ],

    PIIType.PAN: [
        # PAN format: 5 letters, 4 digits, 1 letter (e.g. ABCDE1234F)
        r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b",
    ],

    PIIType.PHONE: [
        # Indian mobile numbers (10 digits starting with 6-9)
        r"\b(?:\+91[\s\-]?)?[6-9]\d{9}\b",
        # With country code variations
        r"\b0091[\s\-]?[6-9]\d{9}\b",
    ],

    PIIType.UPI: [
        # UPI ID formats: username@bank
        r"\b[\w.\-]{3,}@(?:okaxis|okhdfcbank|okicici|oksbi|paytm|ybl|apl|ibl|axl|upi)\b",
        # Generic UPI
        r"\b[\w.\-]+@[a-z]{3,}\b",
    ],

    PIIType.IFSC: [
        # IFSC: 4 letters + 0 + 6 alphanumeric
        r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
    ],

    PIIType.BANK_ACCOUNT: [
        # Bank account numbers (9 to 18 digits)
        r"\b(?:A/c|account|acct|a/c)[\s:]*[0-9]{9,18}\b",
        r"\b[0-9]{9,18}\b(?=.*(?:bank|account|savings|current|salary))",
    ],

    PIIType.CREDIT_CARD: [
        # 16-digit card numbers (with or without spaces/dashes)
        r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b",
        r"\b\d{4}[\s\-]\d{4}[\s\-]\d{4}[\s\-]\d{4}\b",
    ],

    PIIType.PASSPORT: [
        # Indian passport: 1 letter + 7 digits
        r"\b[A-PR-WYa-pr-wy][1-9]\d\s?\d{4}[1-9]\b",
    ],

    PIIType.EMAIL: [
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    ],
}


# ─── Finding Data Class ───────────────────────────────────────────────────────

@dataclass
class PIIFinding:
    pii_type:   PIIType
    value:      str           # The matched (optionally redacted) value
    risk_level: str
    location:   str           # File path or "clipboard" or "text"
    line_number: int = 0
    context:    str = ""      # Surrounding text (truncated for privacy)

    def redacted_value(self) -> str:
        """Returns a redacted version safe to show in alerts."""
        val = self.value
        if self.pii_type == PIIType.AADHAAR:
            return val[:4] + " XXXX XXXX"
        elif self.pii_type in (PIIType.CREDIT_CARD, PIIType.BANK_ACCOUNT):
            return "XXXX-XXXX-XXXX-" + val[-4:]
        elif self.pii_type == PIIType.PAN:
            return val[:3] + "XX" + val[5:]
        elif self.pii_type == PIIType.PHONE:
            return val[:3] + "XXXXXXX"
        return val[:4] + "****"

    def __str__(self):
        return (
            f"[{self.risk_level}] {self.pii_type.value.upper()} detected: "
            f"'{self.redacted_value()}' in {self.location}"
        )


@dataclass
class ScanResult:
    location:   str
    findings:   List[PIIFinding] = field(default_factory=list)
    is_safe:    bool = True
    risk_score: float = 0.0

    def summary(self) -> str:
        if self.is_safe:
            return f"✅ SAFE — No PII detected in: {self.location}"
        critical = [f for f in self.findings if f.risk_level == "CRITICAL"]
        high     = [f for f in self.findings if f.risk_level == "HIGH"]
        return (
            f"🚨 RISK DETECTED — {len(self.findings)} PII item(s) found in: {self.location}\n"
            f"   Critical: {len(critical)} | High: {len(high)} | "
            f"Risk Score: {self.risk_score:.2f}"
        )


# ─── DLP Scanner ─────────────────────────────────────────────────────────────

class DLPScanner:
    """
    Personal Data Loss Prevention Scanner.
    Scans text / files for sensitive Indian PII using regex + spaCy NER.
    Runs entirely locally — zero cloud calls.
    """

    def __init__(self, use_spacy: bool = True):
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        self._nlp = None

        # Compile all regex patterns
        self._compiled: Dict[PIIType, List[re.Pattern]] = {}
        for pii_type, patterns in PII_PATTERNS.items():
            self._compiled[pii_type] = [
                re.compile(p, re.IGNORECASE | re.MULTILINE)
                for p in patterns
            ]

        if self.use_spacy:
            self._load_spacy()

    def _load_spacy(self):
        try:
            self._nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("⚠️  spaCy model not found. Run: python -m spacy download en_core_web_sm")
            self.use_spacy = False

    # ── Core Text Scanner ──────────────────────────────────────────────────────

    def scan_text(self, text: str, location: str = "text") -> ScanResult:
        """
        Scan a string of text for PII.
        Returns a ScanResult with all findings.
        """
        findings: List[PIIFinding] = []
        lines = text.split("\n")

        # 1. Regex-based PII detection
        for pii_type, patterns in self._compiled.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    val = match.group(0)

                    # Find line number
                    pos = match.start()
                    line_num = text[:pos].count("\n") + 1
                    context_line = lines[line_num - 1] if line_num <= len(lines) else ""

                    findings.append(PIIFinding(
                        pii_type   = pii_type,
                        value      = val,
                        risk_level = RISK_LEVEL[pii_type],
                        location   = location,
                        line_number = line_num,
                        context    = context_line[:80],
                    ))

        # 2. spaCy NER for person names and addresses
        if self.use_spacy and self._nlp and len(text) < 100_000:
            doc = self._nlp(text[:10_000])  # Limit to 10K chars
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    findings.append(PIIFinding(
                        pii_type   = PIIType.PERSON_NAME,
                        value      = ent.text,
                        risk_level = RISK_LEVEL[PIIType.PERSON_NAME],
                        location   = location,
                        context    = ent.sent.text[:80],
                    ))
                elif ent.label_ in ("GPE", "LOC", "FAC"):
                    findings.append(PIIFinding(
                        pii_type   = PIIType.ADDRESS,
                        value      = ent.text,
                        risk_level = RISK_LEVEL[PIIType.ADDRESS],
                        location   = location,
                        context    = ent.sent.text[:80],
                    ))

        # 3. Deduplicate (same type + same value)
        seen = set()
        unique_findings = []
        for f in findings:
            key = (f.pii_type, f.value.strip())
            if key not in seen:
                seen.add(key)
                unique_findings.append(f)

        risk_score = self._compute_risk_score(unique_findings)
        return ScanResult(
            location   = location,
            findings   = unique_findings,
            is_safe    = len(unique_findings) == 0,
            risk_score = risk_score,
        )

    # ── File Scanner ───────────────────────────────────────────────────────────

    def scan_file(self, file_path: str) -> ScanResult:
        """
        Scan a file for PII. Supports: .txt, .csv, .json, .pdf, .docx
        """
        path = Path(file_path)
        if not path.exists():
            return ScanResult(location=file_path, is_safe=True, risk_score=0.0)

        ext = path.suffix.lower()
        text = ""

        try:
            if ext in (".txt", ".csv", ".json", ".xml", ".log", ".md"):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()

            elif ext == ".pdf":
                text = self._extract_pdf(path)

            elif ext in (".docx", ".doc"):
                text = self._extract_docx(path)

            elif ext in (".xlsx", ".xls"):
                text = self._extract_excel(path)

            else:
                # Try reading as plain text
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read(50_000)  # Read only first 50K chars
                except Exception:
                    return ScanResult(location=file_path, is_safe=True)

        except Exception as e:
            print(f"⚠️  Could not read {file_path}: {e}")
            return ScanResult(location=file_path, is_safe=True)

        return self.scan_text(text, location=str(path))

    # ── Clipboard Scanner ──────────────────────────────────────────────────────

    def scan_clipboard(self) -> ScanResult:
        """Scan current clipboard contents for PII."""
        try:
            import subprocess
            if os.name == "nt":
                # Windows clipboard
                result = subprocess.run(
                    ["powershell", "-command", "Get-Clipboard"],
                    capture_output=True, text=True, timeout=3
                )
                text = result.stdout
            else:
                # Linux/macOS
                result = subprocess.run(
                    ["xclip", "-selection", "clipboard", "-o"],
                    capture_output=True, text=True, timeout=3
                )
                text = result.stdout
        except Exception:
            return ScanResult(location="clipboard", is_safe=True)

        return self.scan_text(text, location="clipboard")

    # ── Directory Scanner ──────────────────────────────────────────────────────

    def scan_directory(self, directory: str, max_files: int = 100) -> List[ScanResult]:
        """
        Scan all supported files in a directory recursively.
        Returns list of ScanResults with findings.
        """
        results = []
        supported = {".txt", ".csv", ".json", ".pdf", ".docx", ".xlsx", ".log", ".md"}
        dir_path = Path(directory).expanduser()

        count = 0
        for file_path in dir_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in supported:
                result = self.scan_file(str(file_path))
                if not result.is_safe:
                    results.append(result)
                count += 1
                if count >= max_files:
                    break

        return results

    # ── Private Helpers ────────────────────────────────────────────────────────

    def _compute_risk_score(self, findings: List[PIIFinding]) -> float:
        if not findings:
            return 0.0
        weights = {"CRITICAL": 1.0, "HIGH": 0.7, "MEDIUM": 0.4, "LOW": 0.1}
        total = sum(weights.get(f.risk_level, 0.1) for f in findings)
        return min(total / max(1, len(findings)) + (len(findings) * 0.05), 1.0)

    def _extract_pdf(self, path: Path) -> str:
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages[:20])
        except ImportError:
            try:
                import PyPDF2
                with open(path, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    return "\n".join(
                        page.extract_text() for page in reader.pages[:20]
                        if page.extract_text()
                    )
            except ImportError:
                print("⚠️  Install pdfplumber or PyPDF2 for PDF scanning: pip install pdfplumber")
                return ""

    def _extract_docx(self, path: Path) -> str:
        try:
            from docx import Document
            doc = Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            print("⚠️  Install python-docx for .docx scanning: pip install python-docx")
            return ""

    def _extract_excel(self, path: Path) -> str:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            lines = []
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    lines.append(" ".join(str(c) for c in row if c is not None))
            return "\n".join(lines[:5000])
        except ImportError:
            print("⚠️  Install openpyxl for Excel scanning: pip install openpyxl")
            return ""


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()

    console.print(Panel.fit(
        "[bold cyan]MEDUSA DLP Scanner — Self Test[/bold cyan]\n"
        "[dim]All processing is local. No data leaves this device.[/dim]",
        border_style="cyan"
    ))

    # Test samples
    test_cases = [
        ("Safe message",
         "Please review the attached quarterly report and let me know your thoughts."),
        ("Aadhaar leak",
         "My Aadhaar number is 2345 6789 0123 and I need verification."),
        ("PAN + Phone leak",
         "My PAN is ABCDE1234F and you can reach me at 9876543210."),
        ("Banking details",
         "Transfer to HDFC Bank, IFSC HDFC0001234, Account 0123456789012."),
        ("UPI + Credit Card",
         "Pay me at ankita@okaxis. Card: 4111 1111 1111 1111"),
        ("Multiple PII",
         "Hi, I'm Priya Sharma. Aadhaar: 1234 5678 9012, PAN: ABCDE1234F, "
         "mobile: +91 9876543210, email: priya@gmail.com"),
    ]

    scanner = DLPScanner(use_spacy=False)  # Set True if spaCy installed

    for label, text in test_cases:
        result = scanner.scan_text(text, location=f"test: {label}")
        console.print(f"\n[bold]Test:[/bold] {label}")
        console.print(f"  [dim]Text:[/dim] {text[:60]}...")
        if result.is_safe:
            console.print("  [green]✅ SAFE — No PII detected[/green]")
        else:
            for finding in result.findings:
                level_color = {
                    "CRITICAL": "red", "HIGH": "orange1",
                    "MEDIUM": "yellow", "LOW": "blue"
                }.get(finding.risk_level, "white")
                console.print(
                    f"  [{level_color}]🚨 [{finding.risk_level}] "
                    f"{finding.pii_type.value.upper()}: "
                    f"{finding.redacted_value()}[/{level_color}]"
                )
            console.print(f"  [bold]Risk Score: {result.risk_score:.2f}[/bold]")
