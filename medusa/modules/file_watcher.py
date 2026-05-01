import time
import os
import logging
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from medusa.modules.dlp_scanner import DLPScanner

logger = logging.getLogger(__name__)

class DLPFileHandler(FileSystemEventHandler):
    def __init__(self, scanner, alert_manager):
        self.scanner = scanner
        self.alerts = alert_manager
        
    def _process_file(self, file_path):
        # We only check plaintext files in the realtime watcher to be lightweight
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ['.txt', '.csv', '.json', '.md']:
            return
            
        # Give OS time to finish writing
        time.sleep(0.5) 
        
        try:
            result = self.scanner.scan_file(file_path)
            if not result.is_safe:
                self.alerts.warn(
                    module="FileWatcher",
                    title="Sensitive File Registered",
                    message=f"PII found in {os.path.basename(file_path)} — Contains {len(result.findings)} matching items."
                )
        except Exception:
            pass

    def on_created(self, event):
        if not event.is_directory:
            self._process_file(event.src_path)
            
    def on_modified(self, event):
        if not event.is_directory:
            self._process_file(event.src_path)


class DirectoryMonitor:
    """Continuously watches a directory for newly added files containing PII."""
    
    def __init__(self, alert_manager, watch_dir):
        self.watch_dir = watch_dir
        self.observer = None
        self.scanner = DLPScanner(use_spacy=False) # Skip NER for speed on realtime ops
        self.handler = DLPFileHandler(self.scanner, alert_manager)
        
    def start(self):
        if not os.path.exists(self.watch_dir):
            os.makedirs(self.watch_dir)
            
        self.observer = Observer()
        self.observer.schedule(self.handler, self.watch_dir, recursive=True)
        self.observer.start()
        logger.info(f"Directory watcher started on {self.watch_dir}")
        
    def stop(self):
        if self.observer:
            self.observer.stop()
            self.observer.join(timeout=2)
        logger.info("Directory watcher stopped")
