from pydantic import BaseModel
from typing import List, Optional

class SystemStatus(BaseModel):
    running: bool
    fps: float
    camera_source: str
    active_rules: List[str]
    uptime_seconds: float
    active_people_count: int = 0
    recent_alert_count: int = 0
    active_tracks: List['TrackInfo'] = []

class TrackInfo(BaseModel):
    id: int
    label: str
    duration: float

class RuleConfigUpdate(BaseModel):
    rule_name: str
    enabled: bool

class ControlCommand(BaseModel):
    command: str  # "start", "stop", "pause", "resume"

class EventLog(BaseModel):
    rule: str
    type: str
    track_id: int
    msg: str
    timestamp: str
    node_id: str
    duration: Optional[float] = None
    direction: Optional[str] = None
    count: Optional[int] = None
    severity: str = "info"  # info, warning, critical
    metadata: Optional[dict] = {}
