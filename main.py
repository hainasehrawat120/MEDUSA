"""
MEDUSA - Main Orchestrator
Entry point that runs DLP Scanner + Scam Detector.

Usage:
    python main.py                    # Full interactive mode
    python main.py --scan-file <path> # Scan a specific file
    python main.py --scan-text "msg"  # Scan a text message
    python main.py --test             # Run all module self-tests
    python main.py --watch            # Watch clipboard continuously
"""

import sys
import os

# Fix Windows Unicode output
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    os.environ["PYTHONIOENCODING"] = "utf-8"
import time
import argparse
from pathlib import Path

# Ensure medusa package is importable
sys.path.insert(0, str(Path(__file__).parent))

from medusa.modules.dlp_scanner     import DLPScanner, ScanResult
from medusa.modules.nlp_scam_detector import ScamDetector, ScamLabel
from medusa.core.alert_manager      import AlertManager, Alert

from medusa.modules.screen_monitor     import ScreenMonitor
from medusa.modules.behavioral_auth    import BehavioralAuthenticator
from medusa.modules.file_watcher       import DirectoryMonitor


# ─── ANSI Banner ─────────────────────────────────────────────────────────────

BANNER = r"""
  ███╗   ███╗███████╗██████╗ ██╗   ██╗███████╗ █████╗
  ████╗ ████║██╔════╝██╔══██╗██║   ██║██╔════╝██╔══██╗
  ██╔████╔██║█████╗  ██║  ██║██║   ██║███████╗███████║
  ██║╚██╔╝██║██╔══╝  ██║  ██║██║   ██║╚════██║██╔══██║
  ██║ ╚═╝ ██║███████╗██████╔╝╚██████╔╝███████║██║  ██║
  ╚═╝     ╚═╝╚══════╝╚═════╝  ╚═════╝ ╚══════╝╚═╝  ╚═╝

  Monitoring & Early Detection Using Secure AI  v1.0
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  🔒 All analysis is local — No data leaves this device
"""


# ─── Interactive Menu ─────────────────────────────────────────────────────────

def print_menu():
    print("""
┌─────────────────────────────────────────────┐
│              MEDUSA Main Menu                │
├─────────────────────────────────────────────┤
│  1. 🔍 Scan a text msg for scams            │
│  2. 📁 Scan a file for sensitive data       │
│  3. 📋 Scan clipboard for PII               │
│  4. 📂 Scan a directory for PII             │
│  5. 🔄 Watch clipboard continuously         │
│  6. 📸 Start Screen Defender (Background)  │
│  7. ⌨️  Behavioral Auth: Enroll Baseline    │
│  8. 🛡️  Behavioral Auth: Start Monitor     │
│  9. 🧪 Run all self-tests                   │
│ 10. ❌ Exit                                  │
└─────────────────────────────────────────────┘
""")


def run_scam_check(detector: ScamDetector, alerts: AlertManager):
    print("\n📝 Enter message to analyze (paste and press Enter twice):")
    lines = []
    try:
        while True:
            line = input()
            if line == "":
                if lines:
                    break
            lines.append(line)
    except EOFError:
        pass
    text = "\n".join(lines)
    if not text.strip():
        print("❌ No text entered.")
        return

    print("\n🔄 Analyzing...")
    result = detector.detect(text)
    print(f"\n{result}")

    if result.is_scam:
        alerts.critical(
            module="ScamDetector",
            title=f"Scam Detected: {result.label.value.replace('_', ' ').title()}",
            message=f"Risk: {result.risk_score:.0%} | {result.description}",
        )
    else:
        print("✅ Message appears safe.")


def run_file_scan(scanner: DLPScanner, alerts: AlertManager):
    path = input("\n📁 Enter file path to scan: ").strip().strip('"')
    if not Path(path).exists():
        print(f"❌ File not found: {path}")
        return

    print(f"\n🔄 Scanning: {path}")
    result = scanner.scan_file(path)
    print(f"\n{result.summary()}")

    if not result.is_safe:
        for finding in result.findings:
            print(f"  {finding}")
        alerts.critical(
            module="DLPScanner",
            title="Sensitive Data Found in File",
            message=f"{len(result.findings)} PII items in {Path(path).name} — Risk: {result.risk_score:.2f}",
        )


def run_clipboard_scan(scanner: DLPScanner, alerts: AlertManager):
    print("\n🔄 Scanning clipboard...")
    result = scanner.scan_clipboard()
    print(f"\n{result.summary()}")
    if not result.is_safe:
        for finding in result.findings:
            print(f"  {finding}")
        alerts.warn(
            module="DLPScanner",
            title="PII Detected in Clipboard",
            message=f"{len(result.findings)} sensitive items in clipboard",
        )


def run_directory_scan(scanner: DLPScanner, alerts: AlertManager):
    directory = input("\n📂 Enter directory path to scan: ").strip().strip('"')
    if not Path(directory).exists():
        print(f"❌ Directory not found: {directory}")
        return

    print(f"\n🔄 Scanning directory: {directory} (this may take a moment...)")
    results = scanner.scan_directory(directory)
    risky = [r for r in results if not r.is_safe]
    print(f"\n📊 Scan complete. {len(risky)} files with PII found.")
    for result in risky:
        print(f"\n{result.summary()}")
        for finding in result.findings[:5]:  # Show first 5
            print(f"  {finding}")
        if len(result.findings) > 5:
            print(f"  ... and {len(result.findings) - 5} more findings.")

    if risky:
        alerts.critical(
            module="DLPScanner",
            title="PII Found in Directory Scan",
            message=f"{len(risky)} files contain sensitive data in {directory}",
        )


def watch_clipboard(scanner: DLPScanner, detector: ScamDetector, alerts: AlertManager):
    print("\n👁️  Watching clipboard for PII and scams. Press Ctrl+C to stop.\n")
    last_text = ""
    try:
        while True:
            # Get clipboard text
            import subprocess
            try:
                if os.name == "nt":
                    result = subprocess.run(
                        ["powershell", "-command", "Get-Clipboard"],
                        capture_output=True, text=True, timeout=2
                    )
                    text = result.stdout.strip()
                else:
                    result = subprocess.run(
                        ["xclip", "-selection", "clipboard", "-o"],
                        capture_output=True, text=True, timeout=2
                    )
                    text = result.stdout.strip()
            except Exception:
                text = ""

            if text and text != last_text:
                last_text = text
                print(f"\r🔎 Changed — analyzing... ", end="", flush=True)

                # PII check
                dlp_result = scanner.scan_text(text, location="clipboard")
                if not dlp_result.is_safe:
                    for finding in dlp_result.findings:
                        print(f"\n  🚨 PII: {finding}")
                    alerts.critical("DLPScanner", "PII in Clipboard",
                                    f"{len(dlp_result.findings)} sensitive items copied")

                # Scam check (only for text-like content > 20 chars)
                if len(text) > 20:
                    scam_result = detector.detect(text)
                    if scam_result.is_scam:
                        print(f"\n  🚨 SCAM: {scam_result}")
                        alerts.critical("ScamDetector",
                                        f"Scam Copied: {scam_result.label.value}",
                                        scam_result.description)
                    else:
                        print(f"\r✅ Clipboard safe ({len(text)} chars)     ", end="")

            time.sleep(1.5)
    except KeyboardInterrupt:
        print("\n\n👋 Clipboard watch stopped.")


def run_self_tests(scanner: DLPScanner, detector: ScamDetector):
    print("\n" + "="*50)
    print("🧪 Running MEDUSA Self-Tests")
    print("="*50)

    # DLP tests
    print("\n[DLP Scanner Tests]")
    dlp_cases = [
        ("Aadhaar",   "My number: 2345 6789 0123",           True),
        ("PAN",       "PAN: ABCDE1234F",                      True),
        ("Phone",     "Call me at 9876543210",                True),
        ("Safe text", "The meeting is scheduled for Monday.", False),
    ]
    dlp_pass = 0
    for name, text, should_flag in dlp_cases:
        result = scanner.scan_text(text)
        flagged = not result.is_safe
        status = "✅ PASS" if flagged == should_flag else "❌ FAIL"
        print(f"  {status} | {name}: expected={'flagged' if should_flag else 'safe'}, got={'flagged' if flagged else 'safe'}")
        if flagged == should_flag:
            dlp_pass += 1

    # Scam detection tests
    print("\n[Scam Detector Tests]")
    scam_cases = [
        ("OTP scam",     "Please share your OTP immediately to verify your account!", True),
        ("Lottery fraud","Congratulations! You have won ₹25 lakh in RBI Lucky draw!",  True),
        ("KYC fraud",    "Your KYC will expire in 24 hours. Update now!",               True),
        ("Safe msg",     "Hi, are you coming for the team lunch tomorrow?",             False),
    ]
    scam_pass = 0
    for name, text, should_flag in scam_cases:
        result = detector.detect(text)
        status = "✅ PASS" if result.is_scam == should_flag else "❌ FAIL"
        print(f"  {status} | {name}: label={result.label.value}, conf={result.confidence:.0%}")
        if result.is_scam == should_flag:
            scam_pass += 1

    total = len(dlp_cases) + len(scam_cases)
    passed = dlp_pass + scam_pass
    print(f"\n📊 Results: {passed}/{total} tests passed")
    return passed == total


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def main():
    print(BANNER)

    parser = argparse.ArgumentParser(
        description="MEDUSA — Edge AI Cybersecurity System"
    )
    parser.add_argument("--scan-file",  metavar="PATH", help="Scan a file for PII")
    parser.add_argument("--scan-text",  metavar="TEXT", help="Scan text for scams")
    parser.add_argument("--scan-dir",   metavar="DIR",  help="Scan directory for PII")
    parser.add_argument("--watch",      action="store_true", help="Watch clipboard continuously")
    parser.add_argument("--test",       action="store_true", help="Run self-tests and exit")
    parser.add_argument("--no-spacy",   action="store_true", help="Disable spaCy NER")
    parser.add_argument("--no-hf",      action="store_true", help="Disable HuggingFace fallback")
    
    parser.add_argument("--screen",     action="store_true", help="Start background screen monitor")
    parser.add_argument("--enroll",     action="store_true", help="Enroll behavioral auth baseline")
    parser.add_argument("--auth",       action="store_true", help="Start behavioral auth monitoring")
    parser.add_argument("--watch-dir",  metavar="WDIR", help="Start realtime directory watch")
    args = parser.parse_args()

    # Initialize modules
    print("🔄 Loading MEDUSA modules...")
    alerts  = AlertManager(log_dir="logs")
    scanner = DLPScanner(use_spacy=not args.no_spacy)
    detector = ScamDetector(use_hf_fallback=not args.no_hf)
    
    screen_mon = ScreenMonitor(alerts)
    behav_auth = BehavioralAuthenticator(alerts)
    dir_mon = None
    if args.watch_dir:
        dir_mon = DirectoryMonitor(alerts, args.watch_dir)
        
    print("✅ MEDUSA ready.\n")

    # Non-interactive modes
    if args.scan_file:
        result = scanner.scan_file(args.scan_file)
        print(result.summary())
        for f in result.findings:
            print(f"  {f}")
        return

    if args.scan_text:
        result = detector.detect(args.scan_text)
        print(result)
        return

    if args.scan_dir:
        results = scanner.scan_directory(args.scan_dir)
        for r in results:
            if not r.is_safe:
                print(r.summary())
        return

    if args.watch:
        watch_clipboard(scanner, detector, alerts)
        return

    if args.watch_dir and dir_mon:
        dir_mon.start()
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            dir_mon.stop()
        return

    if args.screen:
        screen_mon.start()
        print("📸 Screen monitor running in background. Press Ctrl+C to stop.")
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            screen_mon.stop()
        return
        
    if args.enroll:
        behav_auth.start_enrollment()
        return
        
    if args.auth:
        behav_auth.start_monitoring()
        print("🛡️ Behavioral auth running in background. Press Ctrl+C to stop.")
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            behav_auth.stop()
        return

    if args.test:
        success = run_self_tests(scanner, detector)
        sys.exit(0 if success else 1)

    # Interactive menu
    while True:
        print_menu()
        try:
            choice = input("Select option (1-7): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 MEDUSA shutting down. Stay safe!")
            break

        if choice == "1":
            run_scam_check(detector, alerts)
        elif choice == "2":
            run_file_scan(scanner, alerts)
        elif choice == "3":
            run_clipboard_scan(scanner, alerts)
        elif choice == "4":
            run_directory_scan(scanner, alerts)
        elif choice == "5":
            watch_clipboard(scanner, detector, alerts)
        elif choice == "6":
            screen_mon.start()
            print("📸 Screen monitor started in background.")
        elif choice == "7":
            behav_auth.start_enrollment()
        elif choice == "8":
            behav_auth.start_monitoring()
            print("🛡️ Behavioral Auth monitor started in background.")
        elif choice == "9":
            run_self_tests(scanner, detector)
        elif choice == "10":
            print("\n👋 MEDUSA shutting down. Stay safe!")
            screen_mon.stop()
            behav_auth.stop()
            break
        else:
            print("❌ Invalid option. Please enter 1-10.")


if __name__ == "__main__":
    main()
