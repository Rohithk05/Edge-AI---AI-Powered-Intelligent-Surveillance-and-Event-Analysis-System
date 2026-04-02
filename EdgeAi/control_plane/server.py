from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from control_plane.api import core_endpoints, frontend, qa
from app.core.system import SurveillanceSystem
import threading
import uvicorn

# Initialize the Core System
# We create it here so it persists across requests
edge_system = SurveillanceSystem()

# Inject into router
core_endpoints.system_instance = edge_system

def create_app() -> FastAPI:
    app = FastAPI(title="Edge AI Control Plane", version="1.0")

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API Routes
    app.include_router(core_endpoints.router, prefix="/api")
    app.include_router(qa.router, prefix="/api")
    
    # Frontend Routes (Root)
    app.include_router(frontend.router)

    # Static Files (for UI)
    # Ensure directory exists
    import os
    if not os.path.exists("control_plane/static"):
        os.makedirs("control_plane/static")
    
    app.mount("/static", StaticFiles(directory="control_plane/static"), name="static")

    @app.on_event("startup")
    async def startup_event():
        # Auto-start the surveillance in the background
        edge_system.start_in_thread()

    @app.on_event("shutdown")
    async def shutdown_event():
        edge_system.stop()

    return app

app = create_app()

if __name__ == "__main__":
    uvicorn.run("control_plane.server:app", host="0.0.0.0", port=8000, reload=True)
