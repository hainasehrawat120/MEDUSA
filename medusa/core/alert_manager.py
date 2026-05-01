"""
MEDUSA — Alert Manager
Handles desktop notifications and console alerts.
Cross-platform: Windows, Linux (Jetson), macOS.
"""

import os
import time
import logging
import json
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path


@dataclass
class Alert:
    title:       str
    message:     str
    severity:    str        # "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"
    module:      str        # Which module triggered it
    timestamp:   str = ""
    action_taken: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    @property
    def icon(self) -> str:
        return {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡",
                "LOW": "🔵", "INFO": "⚪"}.get(self.severity, "⚪")


class AlertManager:
    """
    Manages and dispatches MEDUSA security alerts.
    - Desktop popup notifications (via plyer)
    - Rich console output
    - Local JSON log file (encrypted optional)
    """

    def __init__(self, log_dir: str = "logs"):
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(exist_ok=True)
        self._log_file = self._log_dir / f"medusa_{datetime.now().strftime('%Y%m%d')}.jsonl"
        self._plyer_available = self._check_plyer()
        self._alert_count = 0

    def _check_plyer(self) -> bool:
        try:
            import plyer
            return True
        except ImportError:
            return False

    def send(self, alert: Alert):
        """Dispatch an alert through all configured channels."""
        self._alert_count += 1
        self._console_print(alert)
        self._log_to_file(alert)
        if alert.severity in ("CRITICAL", "HIGH"):
            self._desktop_notify(alert)

    def _console_print(self, alert: Alert):
        color_map = {
            "CRITICAL": "\033[91m",  # Red
            "HIGH":     "\033[93m",  # Yellow
            "MEDIUM":   "\033[94m",  # Blue
            "LOW":      "\033[96m",  # Cyan
            "INFO":     "\033[97m",  # White
        }
        reset = "\033[0m"
        color = color_map.get(alert.severity, reset)
        print(f"\n{color}{alert.icon} [{alert.severity}] MEDUSA — {alert.module}{reset}")
        print(f"  {alert.title}")
        print(f"  {alert.message}")
        print(f"  {datetime.now().strftime('%H:%M:%S')}")

    def _desktop_notify(self, alert: Alert):
        if not self._plyer_available:
            return
        try:
            from plyer import notification
            notification.notify(
                title=f"MEDUSA {alert.icon} {alert.title}",
                message=alert.message[:256],
                app_name="MEDUSA Security",
                timeout=8,
            )
        except Exception:
            pass  # Silently fail if display not available

    def _log_to_file(self, alert: Alert):
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(alert)) + "\n")

    def info(self, module: str, title: str, message: str):
        self.send(Alert(title=title, message=message, severity="INFO", module=module))

    def warn(self, module: str, title: str, message: str):
        self.send(Alert(title=title, message=message, severity="MEDIUM", module=module))

    def critical(self, module: str, title: str, message: str):
        self.send(Alert(title=title, message=message, severity="CRITICAL", module=module))
