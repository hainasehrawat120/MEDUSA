import os
import time
import pickle
import numpy as np
import threading
from pathlib import Path
from sklearn.ensemble import IsolationForest

from medusa.modules.keystroke_listener import KeystrokeListener
from medusa.modules.mouse_tracker import MouseTracker
import logging

logger = logging.getLogger(__name__)

class BehavioralAuthenticator:
    """Uses Keystroke and Mouse dynamics with IsolationForest to detect imposters."""
    def __init__(self, alert_manager, models_dir="medusa/models"):
        self.alert_manager = alert_manager
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.models_dir / "user_baseline.pkl"
        
        self.model = None
        self.running = False
        self._thread = None
        
        self.kbd = KeystrokeListener()
        self.mouse = MouseTracker()
        
        self.enrollment_data = []
        
        self._load_model()
        
    def _load_model(self):
        if self.model_path.exists():
            try:
                with open(self.model_path, "rb") as f:
                    self.model = pickle.load(f)
                logger.info("Behavioral baseline loaded.")
            except Exception as e:
                logger.error(f"Failed to load baseline: {e}")
                
    def _extract_feature_vector(self, kbd_data, mouse_data):
        if len(kbd_data) < 5 or len(mouse_data) < 5:
            return None
            
        dwells = np.array([x[0] for x in kbd_data])
        flights = np.array([x[1] for x in kbd_data])
        vels = np.array(mouse_data)
        
        # 6-dimensional feature vector summarizing the window
        return np.array([
            float(np.mean(dwells)), float(np.std(dwells)),
            float(np.mean(flights)), float(np.std(flights)),
            float(np.mean(vels)), float(np.std(vels))
        ])
        
    def start_enrollment(self, max_samples=20):
        """Train the IsolationForest anomaly detector on local usage."""
        if self.running: return
        self.enrollment_data = []
        logger.info("Enrollment started. Please type and use the mouse naturally...")
        self.kbd.start()
        self.mouse.start()
        
        import sys
        
        while len(self.enrollment_data) < max_samples:
            time.sleep(5) # Gather data in 5-second windows
            kd = self.kbd.get_features()
            md = self.mouse.get_features()
            vec = self._extract_feature_vector(kd, md)
            
            if vec is not None:
                self.enrollment_data.append(vec)
                print(f"\r[Enrollment Progress] {len(self.enrollment_data)}/{max_samples} ", end='')
                sys.stdout.flush()
                
        print()
        self.kbd.stop()
        self.mouse.stop()
        
        X = np.vstack(self.enrollment_data)
        # IsolationForest flags anomalies by building random trees
        clf = IsolationForest(contamination=0.05, random_state=42)
        clf.fit(X)
        
        with open(self.model_path, "wb") as f:
            pickle.dump(clf, f)
            
        self.model = clf
        logger.info("Enrollment complete. Baseline saved.")
        
    def start_monitoring(self):
        """Continuously check user behavior against the model."""
        if not self.model:
            logger.warning("No baseline found. Cannot start monitoring.")
            return
            
        if self.running: return
        self.running = True
        
        self.kbd.start()
        self.mouse.start()
        
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info("Behavioral monitoring active.")
        
    def stop(self):
        self.running = False
        self.kbd.stop()
        self.mouse.stop()
        if self._thread:
            self._thread.join(timeout=2)
            
    def _monitor_loop(self):
        consecutive_anomalies = 0
        while self.running:
            time.sleep(10) # Eval window
            kd = self.kbd.get_features()
            md = self.mouse.get_features()
            
            vec = self._extract_feature_vector(kd, md)
            if vec is not None and self.model is not None:
                # Returns 1 for inliers, -1 for outliers
                pred = self.model.predict(vec.reshape(1, -1))
                if pred[0] == -1:
                    consecutive_anomalies += 1
                else:
                    consecutive_anomalies = max(0, consecutive_anomalies - 1)
                    
                if consecutive_anomalies >= 2: # 2 consecutive warnings trigger an alert
                    self.alert_manager.critical(
                        module="BehavioralAuth",
                        title="Intrusion Detected",
                        message="Typing/Mouse patterns deviated from your baseline model!"
                    )
                    consecutive_anomalies = 0 # reset
