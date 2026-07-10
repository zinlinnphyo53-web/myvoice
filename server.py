"""
VoxCPM2 Voice Cloning Microservice
----------------------------------
This is the REAL inference service. It loads OpenBMB's open-source
VoxCPM2 model (https://huggingface.co/openbmb/VoxCPM2) once at startup
and exposes two HTTP endpoints that the Express/Node backend proxies to:

  GET  /health         -> model load status + device info
  POST /clone           -> multipart form:
                              text            (str, required)  Burmese/other text to speak
                              reference_audio (file, required) 3-10s clean reference clip
                              reference_text  (str, optional)  transcript of the reference clip
                              cfg_value       (float, optional) guidance scale, default 2.0
                              inference_steps (int, optional)  default 10
                           -> returns audio/wav bytes (actual cloned speech)

Why a separate Python service instead of calling a hosted API?
VoxCPM2 is NOT available on serverless Hugging Face Inference
Endpoints (it needs a custom `voxcpm` package + local GPU execution),
so it must be self-hosted. This service is that host.

Requirements:
  - Python >= 3.10
  - NVIDIA GPU with >= 16GB VRAM (CPU works but is very slow)
  - CUDA >= 12.0 drivers
  - pip install -r requirements.txt
    (first run also downloads model weights from Hugging Face, ~4-5GB)

Run:
  uvicorn server:app --host 0.0.0.0 --port 8001
"""

import io
import logging
import os
import tempfile

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("voxcpm-service")

app = FastAPI(title="VoxCPM2 Voice Cloning Service")

MODEL_ID = os.environ.get("VOXCPM_MODEL_ID", "openbmb/VoxCPM2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_model = None  # lazy-loaded singleton


def get_model():
    """Load VoxCPM2 once and cache it. Raises a clear error if the
    optional `voxcpm` package isn't installed, since it's not on PyPI
    under a totally standard name across versions."""
    global _model
    if _model is not None:
        return _model

    try:
        from voxcpm import VoxCPM
    except ImportError as e:
        raise RuntimeError(
            "The 'voxcpm' package is not installed. Run: "
            "pip install voxcpm  (see https://huggingface.co/openbmb/VoxCPM2 "
            "for the exact install command, it may need --pre or a git install "
            "depending on release)."
        ) from e

    log.info(f"Loading VoxCPM2 ({MODEL_ID}) on {DEVICE} ... this can take a minute.")
    _model = VoxCPM.from_pretrained(MODEL_ID, device=DEVICE)
    log.info("VoxCPM2 loaded.")
    return _model


@app.on_event("startup")
async def warm_start():
    # Don't block server startup on model download; load lazily on first
    # request instead, but log clearly if it's missing so it fails fast.
    try:
        import voxcpm  # noqa: F401
    except ImportError:
        log.warning(
            "voxcpm package not found yet. /clone will fail until it's installed. "
            "pip install voxcpm"
        )


@app.get("/health")
async def health():
    model_loaded = _model is not None
    voxcpm_installed = True
    try:
        import voxcpm  # noqa: F401
    except ImportError:
        voxcpm_installed = False

    return {
        "status": "ok",
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "voxcpm_installed": voxcpm_installed,
        "model_loaded": model_loaded,
        "model_id": MODEL_ID,
    }


@app.post("/clone")
async def clone(
    text: str = Form(...),
    reference_audio: UploadFile = File(...),
    reference_text: str = Form(""),
    cfg_value: float = Form(2.0),
    inference_steps: int = Form(10),
):
    if not text.strip():
        raise HTTPException(400, "`text` is required")

    ref_bytes = await reference_audio.read()
    if len(ref_bytes) == 0:
        raise HTTPException(400, "`reference_audio` file is empty")

    try:
        model = get_model()
    except RuntimeError as e:
        raise HTTPException(500, str(e))

    # VoxCPM's API takes a path to the reference wav, so write the
    # uploaded clip to a temp file first.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as ref_tmp:
        # Normalize whatever container we got (webm/mp3/wav) into wav via
        # soundfile where possible; if that fails, write raw bytes and let
        # VoxCPM's own loader (torchaudio/ffmpeg backend) handle it.
        try:
            data, sr = sf.read(io.BytesIO(ref_bytes))
            sf.write(ref_tmp.name, data, sr, format="WAV")
        except Exception:
            ref_tmp.write(ref_bytes)
        ref_path = ref_tmp.name

    try:
        log.info(f"Generating cloned speech for text len={len(text)} chars")
        wav = model.generate(
            text=text,
            prompt_wav_path=ref_path,
            prompt_text=reference_text or None,
            cfg_value=cfg_value,
            inference_timesteps=inference_steps,
        )
        # `wav` is expected as a numpy float array at the model's sample rate
        sample_rate = getattr(model, "sample_rate", 16000)

        buf = io.BytesIO()
        sf.write(buf, np.asarray(wav), sample_rate, format="WAV")
        audio_bytes = buf.getvalue()

        return Response(content=audio_bytes, media_type="audio/wav")
    except Exception as e:
        log.exception("VoxCPM2 generation failed")
        raise HTTPException(500, f"Voice cloning failed: {e}")
    finally:
        try:
            os.unlink(ref_path)
        except OSError:
            pass
