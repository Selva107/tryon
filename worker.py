"""Standalone try-on worker. Run N copies for horizontal scaling:
    python worker.py
Set WORKER_MODE=external on the API so it only enqueues."""
import logging
import time

from app.db import Base, engine
from app.jobs import poll_once

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    Base.metadata.create_all(engine)
    logging.info("worker started")
    while True:
        if poll_once() == 0:
            time.sleep(1.5)
