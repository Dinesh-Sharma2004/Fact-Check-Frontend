import os
from pathlib import Path

import numpy as np

try:
    import librosa
except Exception:
    librosa = None

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    import torch
except Exception:
    torch = None

try:
    from transformers import (
        AutoConfig,
        AutoModelForAudioClassification,
        AutoModelForCTC,
        AutoModelForSpeechSeq2Seq,
        AutoProcessor,
    )
except Exception:
    AutoConfig = None
    AutoModelForAudioClassification = None
    AutoModelForCTC = None
    AutoModelForSpeechSeq2Seq = None
    AutoProcessor = None


_asr_pipeline = None
_asr_error = ""
_classifier_pipeline = None
_classifier_error = ""


def _default_model_candidates() -> list[str]:
    root = Path(__file__).resolve().parents[2]
    backend_dir = Path(__file__).resolve().parents[1]
    return [
        os.getenv("SPEECH_ASR_MODEL", "").strip(),
        os.getenv("WHISPER_MODEL_PATH", "").strip(),
        str(backend_dir / "speech_models" / "finetuned-whisper-tiny"),
        str(backend_dir / "models" / "finetuned-whisper-tiny"),
        str(root / "models" / "finetuned-whisper-tiny"),
        "openai/whisper-tiny",
    ]


def _resolve_asr_model() -> str:
    for candidate in _default_model_candidates():
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists() or "/" in candidate:
            return candidate
    return "openai/whisper-tiny"


def _resolve_classifier_model() -> str:
    return os.getenv("SPEECH_CLASSIFIER_MODEL", "").strip()


def _target_sample_rate() -> int:
    try:
        return int(os.getenv("SPEECH_SAMPLE_RATE", "16000"))
    except ValueError:
        return 16000


def _device_id() -> int:
    if torch is not None and torch.cuda.is_available():
        return 0
    return -1


def _torch_device():
    if torch is not None and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu") if torch is not None else None


def _load_audio(path: str) -> dict | str:
    if sf is None:
        raise RuntimeError("soundfile is not installed")

    audio, sample_rate = sf.read(path, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float32, copy=False)
    target_rate = _target_sample_rate()
    if sample_rate != target_rate and librosa is not None:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_rate)
        sample_rate = target_rate

    return {"array": audio, "sampling_rate": sample_rate}


def _is_whisper_pipeline(asr) -> bool:
    model_type = getattr(getattr(asr.get("model"), "config", None), "model_type", "")
    return asr.get("kind") == "seq2seq" or "whisper" in str(model_type).lower()


def _get_whisper():
    """Compatibility wrapper for existing health checks and imports."""
    return _get_speech_asr()


def _get_speech_asr():
    global _asr_error, _asr_pipeline

    if _asr_pipeline is not None:
        return _asr_pipeline

    if torch is None:
        _asr_error = "torch is not installed"
        return None

    if AutoConfig is None or AutoProcessor is None:
        _asr_error = "transformers speech model classes are not installed"
        return None

    model_name = _resolve_asr_model()
    try:
        config = AutoConfig.from_pretrained(model_name)
        processor = AutoProcessor.from_pretrained(model_name)
        device = _torch_device()

        if getattr(config, "model_type", "") == "whisper":
            model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name).to(device)
            kind = "seq2seq"
        else:
            model = AutoModelForCTC.from_pretrained(model_name).to(device)
            kind = "ctc"

        model.eval()
        _asr_pipeline = {
            "kind": kind,
            "model": model,
            "processor": processor,
            "device": device,
        }
        _asr_error = ""
    except Exception as exc:
        _asr_error = str(exc)
        _asr_pipeline = None

    return _asr_pipeline


def get_speech_model_status(load: bool = False) -> dict:
    if load:
        _get_speech_asr()

    return {
        "framework": "huggingface-transformers",
        "model": _resolve_asr_model(),
        "loaded": _asr_pipeline is not None,
        "device": "cuda" if _device_id() == 0 else "cpu",
        "error": _asr_error,
        "classifier_model": _resolve_classifier_model() or None,
        "classifier_loaded": _classifier_pipeline is not None,
        "classifier_error": _classifier_error,
    }


def transcribe_audio(path: str) -> dict:
    asr = _get_speech_asr()
    if asr is None:
        return {"text": "", "error": _asr_error, "provider": "huggingface-transformers"}

    try:
        audio = _load_audio(path)
        processor = asr["processor"]
        model = asr["model"]
        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
        )
        inputs = {key: value.to(asr["device"]) for key, value in inputs.items()}

        with torch.no_grad():
            if _is_whisper_pipeline(asr):
                generate_kwargs = {"task": os.getenv("SPEECH_ASR_TASK", "transcribe")}
                language = os.getenv("SPEECH_LANGUAGE", "").strip()
                if language:
                    generate_kwargs["language"] = language
                predicted_ids = model.generate(**inputs, **generate_kwargs)
                text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
            else:
                logits = model(**inputs).logits
                predicted_ids = torch.argmax(logits, dim=-1)
                text = processor.batch_decode(predicted_ids)[0].strip()
    except Exception as exc:
        return {"text": "", "error": str(exc), "provider": "huggingface-transformers"}

    return {
        "text": text,
        "model": _resolve_asr_model(),
        "provider": "huggingface-transformers",
        "task": os.getenv("SPEECH_ASR_TASK", "transcribe"),
    }


def _get_speech_classifier():
    global _classifier_error, _classifier_pipeline

    if _classifier_pipeline is not None:
        return _classifier_pipeline

    model_name = _resolve_classifier_model()
    if not model_name:
        _classifier_error = "SPEECH_CLASSIFIER_MODEL is not set"
        return None

    if torch is None:
        _classifier_error = "torch is not installed"
        return None

    if AutoModelForAudioClassification is None or AutoProcessor is None:
        _classifier_error = "transformers audio classification classes are not installed"
        return None

    try:
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForAudioClassification.from_pretrained(model_name).to(_torch_device())
        model.eval()
        _classifier_pipeline = {
            "model": model,
            "processor": processor,
            "device": _torch_device(),
        }
        _classifier_error = ""
    except Exception as exc:
        _classifier_error = str(exc)
        _classifier_pipeline = None

    return _classifier_pipeline


def classify_audio(path: str, top_k: int = 5) -> dict:
    classifier = _get_speech_classifier()
    if classifier is None:
        return {"labels": [], "error": _classifier_error, "provider": "huggingface-transformers"}

    try:
        audio = _load_audio(path)
        processor = classifier["processor"]
        model = classifier["model"]
        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
        )
        inputs = {key: value.to(classifier["device"]) for key, value in inputs.items()}

        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits[0], dim=-1)
            scores, ids = torch.topk(probs, k=min(top_k, probs.shape[-1]))

        id2label = getattr(model.config, "id2label", {})
        labels = [
            {"label": id2label.get(int(idx), str(int(idx))), "score": float(score)}
            for score, idx in zip(scores.cpu(), ids.cpu())
        ]
    except Exception as exc:
        return {"labels": [], "error": str(exc), "provider": "huggingface-transformers"}

    return {
        "labels": labels if isinstance(labels, list) else [labels],
        "model": _resolve_classifier_model(),
        "provider": "huggingface-transformers",
    }
