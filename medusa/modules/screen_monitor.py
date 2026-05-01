import threading
import time
import logging
from PIL import Image

try:
    import mss
    import mss.tools
    MSS_AVAILABLE = True
except ImportError:
    MSS_AVAILABLE = False

from medusa.modules.ocr_engine import OCREngine
from medusa.modules.screen_fraud_detector import ScreenFraudDetector

logger = logging.getLogger(__name__)

class ScreenMonitor:
    """Continuously monitors the screen in the background to detect visible threats."""
    
    def __init__(self, alert_manager, interval=5.0):
        self.alert_manager = alert_manager
        self.interval = interval
        self.running = False
        self._thread = None
        
        self.ocr = OCREngine()
        self.detector = ScreenFraudDetector()
        
    def start(self):
        if not MSS_AVAILABLE:
            logger.error("mss library is missing. Screen Monitor cannot start.")
            return
            
        if self.running:
            return
            
        self.running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info(f"ScreenMonitor started (interval: {self.interval}s)")
        
    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info("ScreenMonitor stopped.")
        
    def _monitor_loop(self):
        with mss.mss() as sct:
            monitor = sct.monitors[1]  # primary monitor
            
            while self.running:
                try:
                    sct_img = sct.grab(monitor)
                    # Convert to PIL Image for OCR
                    img = Image.frombytes('RGB', sct_img.size, sct_img.bgra, 'raw', 'BGRX')
                    
                    # Process text
                    text = self.ocr.extract_text(img)
                    result = self.detector.analyze_text(text)
                    
                    if result.is_risky:
                        # Raise Alert
                        self.alert_manager.critical(
                            module="ScreenMonitor",
                            title="Screen Privacy Risk Detected",
                            message=f"Findings: {', '.join(result.findings)} | Focus: {result.description}"
                        )
                except Exception as e:
                    logger.error(f"ScreenMonitor error: {e}")
                
                time.sleep(self.interval)
