# watchdog_ingest.py
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time
from ingest import ingest_pdf
import os

WATCH_DIR = "inbox_pdfs"

class NewPDFHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        if event.src_path.lower().endswith(".pdf"):
            print("Detected new PDF:", event.src_path)
            ingest_pdf(event.src_path)
            print("Ingested", event.src_path)

if __name__ == "__main__":
    os.makedirs(WATCH_DIR, exist_ok=True)
    event_handler = NewPDFHandler()
    observer = Observer()
    observer.schedule(event_handler, WATCH_DIR, recursive=False)
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
