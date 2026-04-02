import json
from datetime import datetime
from pathlib import Path

# Pointing to the root events.jsonl
EVENT_FILE = Path("events.jsonl")

def read_events(limit=None):
    """
    Reads events from the jsonl file.
    If limit is set, returns only the first 'limit' events (oldest first).
    """
    events = []
    if not EVENT_FILE.exists():
        return []

    with EVENT_FILE.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit and i >= limit:
                break
            try:
                obj = json.loads(line)
                # normalize keys: prefer 'message' as canonical
                if "msg" in obj and "message" not in obj:
                    obj["message"] = obj["msg"]
                
                # Ensure timestamp exists
                obj["timestamp"] = obj.get("timestamp") or datetime.utcnow().isoformat()
                
                events.append(obj)
            except Exception:
                continue
    return events
