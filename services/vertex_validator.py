"""Vertex scalp image validation service using TFLite."""

import io
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


class VertexValidatorService:
    """Loads the TFLite vertex classifier and validates scalp images."""

    DEFAULT_THRESHOLD = 0.80
    INPUT_SIZE = (224, 224)

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at: {model_path}")
        self.model_path = model_path
        self.interpreter = Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def validate_bytes(
        self, image_bytes: bytes, threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """Decode image bytes, run TFLite inference, and return verdict payload."""
        cutoff = (
            float(threshold)
            if isinstance(threshold, (int, float))
            else self.DEFAULT_THRESHOLD
        )

        image = (
            Image.open(io.BytesIO(image_bytes))
            .convert("RGB")
            .resize(self.INPUT_SIZE, Image.Resampling.BILINEAR)
        )
        input_data = np.expand_dims(np.array(image, dtype=np.float32), axis=0)

        start_time = time.perf_counter()
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

        prediction = self.interpreter.get_tensor(self.output_details[0]["index"])[0][0]
        confidence = max(0.0, min(1.0, float(prediction)))
        is_valid = bool(confidence >= cutoff)

        return {
            "status": "APPROVED" if is_valid else "REJECTED",
            "is_valid": is_valid,
            "confidence": round(confidence * 100, 2),
            "threshold": round(cutoff, 4),
            "inference_time_ms": inference_time_ms,
            "message": (
                "Valid vertex scalp scan detected."
                if is_valid
                else "Image rejected. Region does not meet vertex standards."
            ),
        }
