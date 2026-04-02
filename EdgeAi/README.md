
Intelligent Edge Video Surveillance System
==========================================

This project is a local-only Edge AI prototype designed for enterprise SaaS. It focuses on modularity, scalability, and production readiness.

Folder Structure Justification
------------------------------

### `app/core/`
**Purpose**: Contains base classes, interfaces, shared utilities, and the central configuration loader.
**Why**: Ensures all modules speak the same language (e.g., standard `Frame` object, `Detection` dataclass). Crucial for avoiding circular dependencies.
**SaaS Scaling**: This becomes the shared library or SDK if we split services.

### `app/ingestion/`
**Purpose**: Handles video streams (Webcam, RTSP, Video Files).
**Why**: Decouples *how* we get frames from *what* we do with them. Allows handling reconnection logic, buffering, and frame skipping independently of inference.
**Edge Trade-off**: Optimized for low latency; drops frames if the pipeline lags.

### `app/inference/`
**Purpose**: Wraps AI models (YOLOv8, etc.).
**Why**: Abstracts the model implementation. We can swap YOLOv8 for v10 or a distilled model without changing the rest of the app.
**Edge Trade-off**: Uses quantized models (TensorRT/ONNX) where possible for CPU/GPU efficiency.

### `app/tracker/`
**Purpose**: Assigns unique IDs to detections (SORT/ByteTrack).
**Why**: Raw detections don't have memory. Tracking allows us to say "Person A entered zone X".
**SaaS Scaling**: Stateless trackers are preferred for horizontal scaling, but here we use stateful lightweight trackers for edge efficiency.

### `app/rules/`
**Purpose**: The business logic engine (e.g., "If Person in ROI > 5s -> Alarm").
**Why**: Separates *detection* (objective) from *interpretation* (subjective).
**SaaS Scaling**: Rules can be dynamically injected via JSON config without code changes.

### `app/privacy/`
**Purpose**: Anonymization (Face Blurring, Masking).
**Why**: GDPR/CCPA compliance.
**Edge Trade-off**: Must run *after* tracking but *before* saving/streaming. Heavy operations here add latency.

### `app/integration/`
**Purpose**: Sends metadata to the "cloud" or local logs (MQTT, HTTP, File).
**Why**: The edge device shouldn't worry about network retries; this layer handles buffering and transmission.

### `config/`
**Purpose**: YAML/JSON configuration files.
**Why**: Configuration-driven behavior allows changing video sources or model parameters without touching code.

### `models/`
**Purpose**: Stores local model weights (e.g., `yolov8n.pt`).
**Why**: No downloading at runtime (restricted environments).

### `main.py`
**Purpose**: The orchestration script that ties everything together in a loop.


## LLM & RAG Integration (Local Admin Assistant)

This project now includes an on-device LLM-powered assistant for querying logs and summarizing events using RAG (Retrieval-Augmented Generation).

### 1. Prerequisites (Install One Validation Runtime)

**Option A: Ollama (Recommended - Easiest)**
1. Download & Install [Ollama](https://ollama.com).
2. Pull a model (e.g., Llama 2, Mistral, or Qwen):
   ```bash
   ollama pull llama2
   # or
   ollama pull mistral
   ```
3. Start the Ollama server (usually runs in background).

**Option B: Llama-cpp-python (Advanced - Direct Integration)**
1. Install binding (requires C++ compiler often):
   ```bash
   pip install llama-cpp-python
   ```
2. Download a GGUF model (search HuggingFace for "TheBloke/Llama-2-7B-Chat-GGUF" or similar).
3. Place `.gguf` file in `models/` directory.
4. Update `config/config.yaml`:
   ```yaml
   llm:
     provider: "llama-cpp"
     model: "models/llama-2-7b-chat.gguf"
   ```

### 2. Install Python Dependencies
```bash
pip install sentence-transformers chromadb simpleaudio fastapi uvicorn
```

### 3. Usage
1. Start the server (handles both Surveillance & API):
   ```bash
   python control_plane/server.py
   ```
2. Open Browser: [http://localhost:8000](http://localhost:8000)
3. Use the **AI Assistant** chat widget in the sidebar to ask questions like:
   - "How many people entered the restricted area today?"
   - "Summarize the last 10 alerts."

### 4. Configuration (`config/config.yaml`)
Add these fields to your config:

```yaml
llm:
  provider: "ollama"       # or "llama-cpp"
  model: "llama2"          # model name for Ollama, or path for llama-cpp

occupancy_threshold: 5     # People count to trigger alarm
enable_beep: true          # Enable audible alarm
```
