# Scalp Image Validator

Web application for **Rootinly** (single vertex capture) and **PeekAI** (5-step guided capture) scalp photography and validation.

## Features

- **Rootinly Capture**: Single-step vertex/crown capture with device tilt guidance and TFLite validation.
- **PeekAI Capture**: 5-step guided flow (`front`, `left_profile`, `right_profile`, `front_down`, `top_crown`) using browser-side MediaPipe `FaceLandmarker` for head-pose guidance and backend TFLite validation for the crown step.
- **Backend Validation**: FastAPI service running `model/vertex_classifier_quant.tflite` via `ai-edge-litert`.

## Project Structure

```text
.
├── main.py                     # FastAPI app & static file server (port 5003)
├── requirements.txt            # Python dependencies
├── services/
│   ├── guided_config.py        # 5-step guided capture targets & tolerances
│   └── vertex_validator.py     # TFLite vertex scalp image validator
├── frontend/
│   ├── index.html              # Capture UI
│   ├── app.js                  # Camera, MediaPipe FaceLandmarker & capture logic
│   └── style.css               # UI styles
├── model/
│   └── vertex_classifier_quant.tflite
└── sound/                      # Audio cues
```

## Setup & Run

1. Create and activate a virtual environment (optional):
   ```bash
   python -m venv venv
   ```
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Start the server:
   ```bash
   python main.py
   ```
   The app starts on `http://127.0.0.1:5003` (override with the `PORT` environment variable) and automatically opens in your browser.

## API Endpoints

- `GET /` — Serves the frontend (`frontend/index.html`)
- `GET /health` — Health check (`{"status": "healthy"}`)
- `GET /api/guided-config` — Returns guided capture step definitions and tolerances
- `POST /validate` — Validates an uploaded image (`file` multipart field, optional `threshold` query parameter, default `0.80`)
