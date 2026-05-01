import time
import math
import logging
import threading
from pynput import mouse

logger = logging.getLogger(__name__)

class MouseTracker:
    """Tracks mouse movement velocity to establish a behavioral baseline."""
    def __init__(self):
        self.running = False
        self.listener = None
        
        self.last_pos = None
        self.last_time = None
        
        self.velocities = []
        self._lock = threading.Lock()
        
    def _on_move(self, x, y):
        t = time.time()
        with self._lock:
            if self.last_pos is not None and self.last_time is not None:
                dt = t - self.last_time
                if dt > 0.001:  # Avoid division by zero
                    dx = x - self.last_pos[0]
                    dy = y - self.last_pos[1]
                    dist = math.sqrt(dx*dx + dy*dy)
                    vel = dist / dt
                    
                    # Bound realistically
                    if 10 < vel < 10000:
                        self.velocities.append(vel)
                        if len(self.velocities) > 500:
                            self.velocities.pop(0)
                        
            self.last_pos = (x, y)
            self.last_time = t

    def start(self):
        if self.running: return
        self.running = True
        self.listener = mouse.Listener(on_move=self._on_move)
        self.listener.start()
        logger.info("Mouse tracker started")
        
    def stop(self):
        self.running = False
        if self.listener:
            self.listener.stop()
        logger.info("Mouse tracker stopped")
        
    def get_features(self):
        """Consume and return the collected velocities."""
        with self._lock:
            data = list(self.velocities)
            self.velocities.clear()
            return data
