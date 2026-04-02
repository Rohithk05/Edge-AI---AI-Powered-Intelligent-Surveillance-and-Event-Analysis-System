import cv2
import time
from datetime import datetime
from typing import List
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from app.core.system import SurveillanceSystem
from control_plane.models import SystemStatus, ControlCommand, RuleConfigUpdate, EventLog, TrackInfo

# Global Reference to the System Instance
# In a larger app, this would be injected via Dependency Injection
system_instance = None 

def get_system():
    if system_instance is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    return system_instance

router = APIRouter()

@router.get("/status", response_model=SystemStatus)
def get_status(sys: SurveillanceSystem = Depends(get_system)):
    """
    Get the high-level health and state of the system.
    """
    return SystemStatus(
        running=sys.running,
        fps=sys.current_fps if hasattr(sys, 'current_fps') else 0.0,
        camera_source=str(sys.stream.source),
        active_rules=[r.name for r in sys.rules if r.enabled],
        uptime_seconds=time.time() - sys.start_time if sys.running else 0.0,
        active_people_count=len(sys.tracker.tracks) if hasattr(sys, 'tracker') and hasattr(sys.tracker, 'tracks') else 0,
        recent_alert_count=len([e for e in sys.dispatcher.recent_events if (datetime.now() - datetime.fromisoformat(e['timestamp'])).total_seconds() < 60]) if hasattr(sys, 'dispatcher') else 0,
        active_tracks=[TrackInfo(id=tid, label=getattr(t, "label", "unknown"), duration=t.dwell_time) for tid, t in sys.tracker.tracks.items()] if hasattr(sys, 'tracker') and hasattr(sys.tracker, 'tracks') else []
    )

@router.post("/control")
def control_system(cmd: ControlCommand, sys: SurveillanceSystem = Depends(get_system)):
    """
    Execute a control command: start, stop, pause, resume.
    """
    if cmd.command == "start":
        if not sys.running:
            sys.start_in_thread() # We need to implement this
    elif cmd.command == "stop":
        sys.stop()
    # Pause/Resume logic to be added to System class if needed
    
    return {"status": "ok", "command": cmd.command}

@router.get("/video_feed")
def video_feed(sys: SurveillanceSystem = Depends(get_system)):
    """
    MJPEG Stream Endpoint.
    """
    return StreamingResponse(
        _generate_frames(sys), 
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

def _generate_frames(sys):
    while True:
        # We need a thread-safe way to get the last processed frame
        # For now, let's assume sys.latest_frame is available.
        if hasattr(sys, 'latest_frame') and sys.latest_frame is not None:
            ret, buffer = cv2.imencode('.jpg', sys.latest_frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            # If no frame, yield a placeholder or wait
            time.sleep(0.1)
        
        # Don't loop too fast if system is slow
        time.sleep(0.03) 

@router.get("/events", response_model=List[EventLog])
def get_recent_events(sys: SurveillanceSystem = Depends(get_system)):
    """
    Return the last N events from memory.
    """
    # We need to add an in-memory event buffer to the system or dispatcher
    return getattr(sys.dispatcher, "recent_events", [])
