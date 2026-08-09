import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, UploadFile

try:
    from models.whisper_model import classify_audio, transcribe_audio
except ModuleNotFoundError:
    from backend.models.whisper_model import classify_audio, transcribe_audio

router = APIRouter()


@router.post("/voice-transcribe")
async def voice_transcribe(file: UploadFile = File(...)):
    temp_name = _save_upload_to_temp_file(file)

    try:
        result = transcribe_audio(temp_name)
        transcript = (result or {}).get("text", "").strip()
        if not transcript:
            return {
                "error": _speech_error_message(result),
                "provider": "unavailable",
                "model": (result or {}).get("model"),
            }

        return {
            "transcript": transcript,
            "transcript_english": transcript,
            "language": "unknown",
            "provider": (result or {}).get("provider", "huggingface-transformers"),
            "model": (result or {}).get("model"),
            "task": (result or {}).get("task"),
        }
    except Exception as exc:
        return {"error": f"Voice transcription failed: {exc}"}
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


@router.post("/voice-classify")
async def voice_classify(file: UploadFile = File(...), top_k: int = 5):
    temp_name = _save_upload_to_temp_file(file)

    try:
        result = classify_audio(temp_name, top_k=max(1, min(top_k, 10)))
        labels = (result or {}).get("labels") or []
        if not labels:
            return {
                "error": _classifier_error_message(result),
                "provider": "unavailable",
                "model": (result or {}).get("model"),
            }
        return {
            "labels": labels,
            "provider": (result or {}).get("provider", "huggingface-transformers"),
            "model": (result or {}).get("model"),
        }
    except Exception as exc:
        return {"error": f"Voice classification failed: {exc}"}
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def _save_upload_to_temp_file(file: UploadFile) -> str:
    suffix = Path(file.filename or "recording.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, prefix="factlens_voice_", suffix=suffix) as tmp:
        temp_name = tmp.name

    with open(temp_name, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return temp_name


def _speech_error_message(result: dict | None) -> str:
    detail = (result or {}).get("error", "")
    base = (
        "Transcription failed. The local HuggingFace speech model could not process "
        "the audio. Check SPEECH_ASR_MODEL/WHISPER_MODEL_PATH and ensure the model "
        "dependencies are installed."
    )
    return f"{base} Details: {detail}" if detail else base


def _classifier_error_message(result: dict | None) -> str:
    detail = (result or {}).get("error", "")
    base = (
        "Speech classification is unavailable. Set SPEECH_CLASSIFIER_MODEL to a "
        "HuggingFace audio-classification checkpoint such as a Wav2Vec2 intent or "
        "keyword model."
    )
    return f"{base} Details: {detail}" if detail else base
