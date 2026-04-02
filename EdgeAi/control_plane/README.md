
Edge AI Control Plane
=====================

This module implements the Operator Control Plane using FastAPI.
It provides a REST API and a lightweight web UI to monitor and control the Edge AI system.

Folder Structure
----------------

### `control_plane/`
**Purpose**: Container for the web server and UI components.
**Why**: Separates the "presentation" and "control" logic from the core "intelligence" (app/).

### `control_plane/api/`
**Purpose**: FastAPI routers creating the REST endpoints.
- `system.py`: Control system state (Start/Stop/Pause/Reload).
- `video.py`: Serves the MJPEG video stream.
- `data.py`: Serves JSON data for the UI (Events, Tracks).

### `control_plane/templates/`
**Purpose**: HTML templates (Jinja2).
**Why**: Server-side rendering is simple, reliable, and "boring". No build steps required (unlike React).

### `control_plane/server.py`
**Purpose**: The FastAPI application factory. Configures CORS, mounts static files, and aggregates routers.

Architecture & Concurrency
--------------------------
The System runs in a **Daemon Thread** alongside the FastAPI server uvicorn loop.
Communication happens via shared memory (the `SurveillanceSystem` singleton instance).

**Trade-offs**:
- **Threading**: We use threading instead of multiprocessing to allow direct access to the latest video frame for the MJPEG stream.
- **Global State**: We inject the `SurveillanceSystem` instance into the API. While usually frowned upon, for a single-device embedded control plane, this is the most efficient and readable pattern.
