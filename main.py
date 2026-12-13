import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional
import webbrowser

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from services import VertexValidatorService, get_guided_capture_config

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "vertex_classifier_quant.tflite"
FRONTEND_DIR = BASE_DIR / "frontend"
INDEX_PATH = FRONTEND_DIR / "index.html"
SOUND_DIR = BASE_DIR / "sound"

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if SOUND_DIR.exists():
    app.mount("/sound", StaticFiles(directory=str(SOUND_DIR)), name="sound")

validator_service = VertexValidatorService(MODEL_PATH)


@app.get("/", response_class=FileResponse)
async def serve_frontend():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found.")
    return FileResponse(str(INDEX_PATH), media_type="text/html")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/api/guided-config")
async def guided_config():
    return get_guided_capture_config()


@app.post("/validate")
async def validate_image(
    file: UploadFile = File(...), threshold: Optional[float] = None
):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid image."
        )

    try:
        image_bytes = await file.read()
        return validator_service.validate_bytes(image_bytes, threshold=threshold)
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to decode image file.")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


def launch_browser(url: str = "http://127.0.0.1:5003"):
    for _ in range(50):
        time.sleep(0.4)
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "5003"))
    threading.Thread(
        target=launch_browser, args=(f"http://127.0.0.1:{port}",), daemon=True
    ).start()
    uvicorn.run(app, host="0.0.0.0", port=port)
