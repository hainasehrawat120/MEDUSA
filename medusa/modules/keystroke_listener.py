import time
import logging
import threading
from pynput import keyboard

logger = logging.getLogger(__name__)

class KeystrokeListener:
    """Tracks raw dwell and flight times between keystrokes to extract behavioral features."""
    
    def __init__(self):
        self.running = False
        self.listener = None
        
        self.key_press_times = {}
        self.dynamics_data = [] # Stores tuples of (dwell_time, flight_time)
        
        self.last_release_time = None
        self._lock = threading.Lock()

    def _on_press(self, key):
        t = time.time()
        try:
            k = key.char
        except AttributeError:
            k = key.name
            
        with self._lock:
            self.key_press_times[k] = t

    def _on_release(self, key):
        t = time.time()
        try:
            k = key.char
        except AttributeError:
            k = key.name
            
        with self._lock:
            if k in self.key_press_times:
                press_t = self.key_press_times.pop(k)
                dwell_time = t - press_t
                
                flight_time = 0.0
                if self.last_release_time is not None:
                    flight_time = press_t - self.last_release_time
                
                # Filter out obvious pauses (keep typical typing bounds)
                if 0 < flight_time < 2.0 and 0 < dwell_time < 1.0:
                    self.dynamics_data.append((dwell_time, flight_time))
                    
                    # Prevent memory leak
                    if len(self.dynamics_data) > 500:
                        self.dynamics_data.pop(0)

            self.last_release_time = t

    def start(self):
        if self.running: return
        self.running = True
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()
        logger.info("Keystroke listener started")

    def stop(self):
        self.running = False
        if self.listener:
            self.listener.stop()
        logger.info("Keystroke listener stopped")
        
    def get_features(self):
        """Consume and return the collected data points."""
        with self._lock:
            data = list(self.dynamics_data)
            self.dynamics_data.clear()
            return data
