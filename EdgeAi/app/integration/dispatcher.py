import json
import logging
import time
from datetime import datetime
from typing import Dict, Any
import os

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("system.log")
    ]
)
logger = logging.getLogger("EdgeAI")

class EventDispatcher:
    """
    Handles the dispatch of business events to external systems.
    In a real SaaS, this would push to MQTT, Kafka, or a REST API.
    Here, it logs to a local JSONL file for audit.
    """
    def __init__(self, log_file: str = "events.jsonl", memory_size: int = 50):
        self.log_file = log_file
        self.recent_events = [] # In-memory buffer for UI
        self.memory_size = memory_size
        
        # Ensure log file exists or create it
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w') as f:
                pass

    def dispatch(self, event: Dict[str, Any]):
        """
        Enriches and sends the event.
        """
        # 1. Enrich with metadata
        event["timestamp"] = datetime.now().isoformat()
        event["node_id"] = "edge-device-01" # Mock ID
        
        # 2. Log to Console (Human readable)
        logger.info(f"[EVENT] {event['msg']}")
        
        # 3. Buffer in Memory for UI
        self.recent_events.insert(0, event)
        if len(self.recent_events) > self.memory_size:
            self.recent_events.pop()
        
        # 4. Persist to Disk (Machine readable)
        try:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            logger.error(f"Failed to write event to disk: {e}")

    def close(self):
        pass
