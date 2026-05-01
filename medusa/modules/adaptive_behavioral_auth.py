"""
MEDUSA — Adaptive Behavioral Authentication

Two-phase system:
  Phase 1 (Enrollment):  User types naturally for ~10 min. System builds personal baseline.
  Phase 2 (Monitoring):  Compares live typing against baseline. Adapts over time.

Detection uses:
  - Personal IsolationForest (tight boundary around YOUR typing)
  - LSTM Autoencoder (reconstruction error — high = intruder)
  - Adaptive threshold that evolves with daily usage
"""

import os
import time
import json
import joblib
import logging
import threading
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

logger = logging.getLogger(__name__)


class AdaptiveBehavioralAuth:
    """
    Learns and continuously adapts to the owner's keystroke patterns.

    How it distinguishes YOU from an intruder:
    ─────────────────────────────────────────────
    1. During enrollment, it records YOUR specific timing features:
       - Hold time: how long you press each key (ms)
       - Flight time: delay between consecutive key presses (ms)
       - Digraph timing: specific key-pair transitions (e.g., t→h, i→n)

    2. It builds a personal IsolationForest that creates a tight
       "decision boundary" around YOUR timing distribution.
       Anyone outside this boundary → INTRUDER.

    3. The LSTM Autoencoder (trained on Colab) tries to reconstruct
       your keystroke sequence. If reconstruction error > threshold,
       the typing pattern is too different from learned humans → INTRUDER.

    4. Every day, if you're consistently authenticated, new data
       gets folded into your baseline (online adaptation).
    """

    ENROLLMENT_SAMPLES = 30       # Number of 5-second windows to collect
    MONITOR_WINDOW_SEC = 10       # Seconds between auth checks
    ANOMALY_STREAK_LIMIT = 3      # Consecutive anomalies before alert
    ADAPTATION_INTERVAL_HR = 24   # Hours between model updates
    MAX_HISTORY_SAMPLES = 500     # Max stored samples for retraining

    def __init__(self, alert_manager=None, models_dir="medusa/models"):
        self.alert_manager = alert_manager
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # File paths
        self.profile_path = self.models_dir / "owner_profile.pkl"
        self.history_path = self.models_dir / "keystroke_history.json"
        self.lstm_path = self.models_dir / "behavioral_lstm.onnx"
        self.config_path = self.models_dir / "behavioral_config.pkl"

        # Runtime state
        self.personal_model = None
        self.scaler = None
        self.lstm_session = None
        self.threshold = None
        self.feature_cols = None
        self.is_enrolled = False
        self.running = False
        self._thread = None

        # Adaptation tracking
        self.session_samples = []
        self.last_adaptation = None
        self.auth_streak = 0  # Consecutive authentic readings

        self._load_profile()
        self._load_lstm()

    # ── Loading ────────────────────────────────────────────────────────────

    def _load_profile(self):
        """Load the owner's personal keystroke profile."""
        if self.profile_path.exists():
            try:
                data = joblib.load(self.profile_path)
                self.personal_model = data["model"]
                self.scaler = data["scaler"]
                self.threshold = data["threshold"]
                self.feature_cols = data.get("feature_cols")
                self.last_adaptation = data.get("last_adaptation")
                self.is_enrolled = True
                logger.info("Owner profile loaded. System ready for authentication.")
            except Exception as e:
                logger.error(f"Failed to load owner profile: {e}")

    def _load_lstm(self):
        """Load the LSTM Autoencoder ONNX model (trained on Colab)."""
        if not ONNX_AVAILABLE or not self.lstm_path.exists():
            logger.info("LSTM ONNX model not available. Using IsolationForest only.")
            return

        try:
            config = joblib.load(self.config_path) if self.config_path.exists() else {}
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.lstm_session = ort.InferenceSession(
                str(self.lstm_path), sess_options=opts,
                providers=["CPUExecutionProvider"]
            )
            if self.threshold is None:
                self.threshold = config.get("threshold", 0.15)
            if self.feature_cols is None:
                self.feature_cols = config.get("feature_cols")
            logger.info("LSTM Autoencoder loaded for sequence anomaly detection.")
        except Exception as e:
            logger.warning(f"Could not load LSTM model: {e}")

    # ── Feature Extraction ─────────────────────────────────────────────────

    @staticmethod
    def extract_timing_features(keystroke_events):
        """
        Convert raw keystroke events into a fixed-size feature vector.

        Each event = (key, press_time, release_time)

        Features extracted per window:
          - Hold times: mean, std, min, max, median
          - Flight times: mean, std, min, max, median
          - Typing speed (keys per second)
          - Pause ratio (% of flight times > 500ms)
        Total: 12 features
        """
        if len(keystroke_events) < 5:
            return None

        hold_times = []
        flight_times = []

        for i, event in enumerate(keystroke_events):
            key, press_t, release_t = event
            hold = release_t - press_t
            if 0 < hold < 2.0:  # Filter unrealistic values
                hold_times.append(hold)

            if i > 0:
                prev_release = keystroke_events[i - 1][2]
                flight = press_t - prev_release
                if -0.5 < flight < 5.0:
                    flight_times.append(flight)

        if len(hold_times) < 3 or len(flight_times) < 3:
            return None

        h = np.array(hold_times)
        f = np.array(flight_times)

        features = np.array([
            np.mean(h), np.std(h), np.min(h), np.max(h), np.median(h),
            np.mean(f), np.std(f), np.min(f), np.max(f), np.median(f),
            len(keystroke_events) / max(
                keystroke_events[-1][2] - keystroke_events[0][1], 0.01
            ),  # typing speed
            np.sum(f > 0.5) / max(len(f), 1),  # pause ratio
        ], dtype=np.float32)

        return features

    # ── Enrollment ─────────────────────────────────────────────────────────

    def enroll(self, keystroke_collector, num_samples=None):
        """
        Phase 1: Enrollment.
        Collects keystroke data while the owner types naturally,
        then builds a personal IsolationForest baseline.

        Args:
            keystroke_collector: Object with .get_events() -> list of (key, press_t, release_t)
            num_samples: Number of 5-second windows to collect
        """
        num_samples = num_samples or self.ENROLLMENT_SAMPLES
        samples = []

        print(f"\n{'='*55}")
        print("  MEDUSA — Behavioral Enrollment")
        print(f"{'='*55}")
        print(f"  Type naturally for ~{num_samples * 5 // 60} minutes.")
        print("  The system will learn YOUR unique typing rhythm.")
        print(f"{'='*55}\n")

        while len(samples) < num_samples:
            time.sleep(5)  # Collect 5 seconds of typing
            events = keystroke_collector.get_events()

            vec = self.extract_timing_features(events)
            if vec is not None:
                samples.append(vec)
                progress = len(samples) / num_samples * 100
                print(f"\r  Enrollment progress: {progress:.0f}% "
                      f"({len(samples)}/{num_samples})", end="", flush=True)

        print(f"\n\n  Enrollment data collected. Building your profile...")

        # Build personal baseline
        X = np.vstack(samples)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.personal_model = IsolationForest(
            n_estimators=200,
            contamination=0.02,  # Very tight boundary — only 2% expected outliers
            random_state=42,
        )
        self.personal_model.fit(X_scaled)

        # Compute personal LSTM threshold if LSTM is available
        if self.lstm_session is not None:
            errors = []
            for sample in X_scaled:
                inp = sample.reshape(1, 1, -1).astype(np.float32)
                try:
                    out = self.lstm_session.run(None, {"keystroke_features": inp})[0]
                    mse = float(np.mean((inp - out) ** 2))
                    errors.append(mse)
                except Exception:
                    pass
            if errors:
                self.threshold = float(np.percentile(errors, 95))

        # Save profile
        self._save_profile(X_scaled)
        self._save_history(X.tolist())

        self.is_enrolled = True
        print(f"  Profile saved. You are now the verified owner.")
        print(f"  Anomaly threshold: {self.threshold:.6f}")
        print(f"{'='*55}\n")

    def _save_profile(self, X_scaled):
        joblib.dump({
            "model": self.personal_model,
            "scaler": self.scaler,
            "threshold": self.threshold,
            "feature_cols": self.feature_cols,
            "last_adaptation": datetime.now().isoformat(),
            "enrolled_at": datetime.now().isoformat(),
        }, self.profile_path)

    def _save_history(self, samples_list):
        """Append new samples to keystroke history for future retraining."""
        history = []
        if self.history_path.exists():
            try:
                history = json.loads(self.history_path.read_text())
            except Exception:
                pass

        history.extend(samples_list)

        # Keep only the most recent samples
        if len(history) > self.MAX_HISTORY_SAMPLES:
            history = history[-self.MAX_HISTORY_SAMPLES:]

        self.history_path.write_text(json.dumps(history))

    # ── Authentication (Single Check) ──────────────────────────────────────

    def authenticate(self, keystroke_events):
        """
        Run a single authentication check against the owner's profile.

        Returns:
            dict with keys:
              - is_owner (bool): True if typing matches the owner
              - confidence (float): 0.0 to 1.0
              - iso_score (float): IsolationForest anomaly score
              - lstm_mse (float or None): LSTM reconstruction error
              - reason (str): Human-readable explanation
        """
        if not self.is_enrolled:
            return {"is_owner": True, "confidence": 0.0, "reason": "Not enrolled yet"}

        vec = self.extract_timing_features(keystroke_events)
        if vec is None:
            return {"is_owner": True, "confidence": 0.0, "reason": "Insufficient data"}

        vec_scaled = self.scaler.transform(vec.reshape(1, -1))

        # --- Check 1: IsolationForest ---
        iso_pred = self.personal_model.predict(vec_scaled)[0]     # 1=normal, -1=anomaly
        iso_score = self.personal_model.decision_function(vec_scaled)[0]

        # --- Check 2: LSTM Reconstruction Error ---
        lstm_mse = None
        if self.lstm_session is not None:
            try:
                inp = vec_scaled.reshape(1, 1, -1).astype(np.float32)
                out = self.lstm_session.run(None, {"keystroke_features": inp})[0]
                lstm_mse = float(np.mean((inp - out) ** 2))
            except Exception:
                pass

        # --- Decision Logic ---
        iso_is_owner = (iso_pred == 1)
        lstm_is_owner = (lstm_mse is not None and lstm_mse <= self.threshold) if lstm_mse else True

        # Both must agree for high-confidence authentication
        is_owner = iso_is_owner and lstm_is_owner

        # Confidence score
        if is_owner:
            confidence = min(0.5 + max(iso_score, 0) * 2.0, 1.0)
        else:
            confidence = max(0.1, 0.5 - max(-iso_score, 0) * 2.0)

        reason = "Typing pattern matches owner" if is_owner else (
            f"Anomaly detected — ISO: {'FAIL' if not iso_is_owner else 'OK'}, "
            f"LSTM MSE: {lstm_mse:.4f} vs threshold {self.threshold:.4f}"
            if lstm_mse else f"IsolationForest flagged anomaly (score: {iso_score:.4f})"
        )

        return {
            "is_owner": is_owner,
            "confidence": confidence,
            "iso_score": float(iso_score),
            "lstm_mse": lstm_mse,
            "reason": reason,
        }

    # ── Continuous Adaptation ──────────────────────────────────────────────

    def adapt(self, recent_samples):
        """
        Online adaptation: retrain the personal model with accumulated data.
        Only called when the user has been consistently authenticated.

        This is NOT reinforcement learning — it's periodic retraining
        with an expanding dataset of verified owner keystroke samples.
        """
        if not self.is_enrolled or len(recent_samples) < 10:
            return

        logger.info(f"Adapting model with {len(recent_samples)} new verified samples...")

        # Load historical data
        history = []
        if self.history_path.exists():
            try:
                history = json.loads(self.history_path.read_text())
            except Exception:
                pass

        # Merge old + new
        all_samples = history + [s.tolist() if hasattr(s, 'tolist') else s for s in recent_samples]

        if len(all_samples) > self.MAX_HISTORY_SAMPLES:
            all_samples = all_samples[-self.MAX_HISTORY_SAMPLES:]

        X = np.array(all_samples, dtype=np.float32)

        # Refit scaler and model on expanded dataset
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.personal_model = IsolationForest(
            n_estimators=200,
            contamination=0.02,
            random_state=42,
        )
        self.personal_model.fit(X_scaled)

        # Update LSTM threshold
        if self.lstm_session is not None:
            errors = []
            for sample in X_scaled:
                inp = sample.reshape(1, 1, -1).astype(np.float32)
                try:
                    out = self.lstm_session.run(None, {"keystroke_features": inp})[0]
                    errors.append(float(np.mean((inp - out) ** 2)))
                except Exception:
                    pass
            if errors:
                self.threshold = float(np.percentile(errors, 95))

        self._save_profile(X_scaled)
        self._save_history([s.tolist() if hasattr(s, 'tolist') else s for s in all_samples])
        self.last_adaptation = datetime.now().isoformat()

        logger.info(f"Adaptation complete. New threshold: {self.threshold:.6f}")

    # ── Monitoring Loop ────────────────────────────────────────────────────

    def start_monitoring(self, keystroke_collector):
        """Start continuous background authentication."""
        if not self.is_enrolled:
            logger.warning("Cannot monitor — not enrolled yet.")
            return
        if self.running:
            return

        self.running = True
        self._thread = threading.Thread(
            target=self._monitor_loop,
            args=(keystroke_collector,),
            daemon=True,
        )
        self._thread.start()
        logger.info("Behavioral monitoring started.")

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)

    def _monitor_loop(self, keystroke_collector):
        anomaly_streak = 0
        verified_samples = []

        while self.running:
            time.sleep(self.MONITOR_WINDOW_SEC)

            events = keystroke_collector.get_events()
            result = self.authenticate(events)

            if result["confidence"] == 0.0:
                continue  # Insufficient data, skip

            if result["is_owner"]:
                anomaly_streak = 0
                self.auth_streak += 1

                # Collect verified samples for adaptation
                vec = self.extract_timing_features(events)
                if vec is not None:
                    verified_samples.append(vec)

                # Periodic adaptation (every 24h worth of verified samples)
                if len(verified_samples) >= 50:
                    self.adapt(verified_samples)
                    verified_samples = []
            else:
                anomaly_streak += 1
                self.auth_streak = 0
                logger.warning(f"Anomaly #{anomaly_streak}: {result['reason']}")

                if anomaly_streak >= self.ANOMALY_STREAK_LIMIT:
                    if self.alert_manager:
                        self.alert_manager.critical(
                            module="BehavioralAuth",
                            title="INTRUDER DETECTED",
                            message=result["reason"],
                        )
                    anomaly_streak = 0

    # ── Status ─────────────────────────────────────────────────────────────

    def status(self):
        return {
            "enrolled": self.is_enrolled,
            "monitoring": self.running,
            "threshold": self.threshold,
            "auth_streak": self.auth_streak,
            "last_adaptation": self.last_adaptation,
            "lstm_available": self.lstm_session is not None,
        }
