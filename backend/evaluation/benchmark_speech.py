import argparse
import csv
import io
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from jiwer import cer, wer
from transformers import AutoConfig, AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    config: str | None
    split: str
    audio_column: str
    text_column: str
    language: str | None = None
    streaming: bool = False


DEFAULT_DATASETS = {
    "librispeech_dummy": DatasetSpec(
        key="librispeech_dummy",
        name="hf-internal-testing/librispeech_asr_dummy",
        config="clean",
        split="validation",
        audio_column="audio",
        text_column="text",
        language="english",
    ),
    "minds14_en_us": DatasetSpec(
        key="minds14_en_us",
        name="PolyAI/minds14",
        config="en-US",
        split="train",
        audio_column="audio",
        text_column="transcription",
        language="english",
        streaming=True,
    ),
    "fleurs_hi_in": DatasetSpec(
        key="fleurs_hi_in",
        name="google/fleurs",
        config="hi_in",
        split="validation",
        audio_column="audio",
        text_column="transcription",
        language="hindi",
        streaming=True,
    ),
}


DEFAULT_MODELS = ["openai/whisper-tiny", "facebook/wav2vec2-base-960h"]


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\u0900-\u097f\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_asr_pipeline(model_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(model_name)
    processor = AutoProcessor.from_pretrained(model_name)

    if getattr(config, "model_type", "") == "whisper":
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name).to(device)
        model.eval()
        return {"kind": "seq2seq", "model": model, "processor": processor, "device": device}

    model = AutoModelForCTC.from_pretrained(model_name).to(device)
    model.eval()
    return {"kind": "ctc", "model": model, "processor": processor, "device": device}


def load_examples(spec: DatasetSpec, max_samples: int):
    dataset = load_dataset(
        spec.name,
        spec.config,
        split=spec.split,
        streaming=spec.streaming,
    )
    dataset = dataset.cast_column(spec.audio_column, Audio(sampling_rate=16000, decode=False))
    return list(islice(dataset, max_samples)) if spec.streaming else dataset.select(range(min(max_samples, len(dataset))))


def decode_audio(audio: dict[str, Any], target_rate: int = 16000) -> dict[str, Any]:
    if "array" in audio and audio.get("array") is not None:
        samples = np.asarray(audio["array"], dtype=np.float32)
        sample_rate = int(audio.get("sampling_rate") or target_rate)
    else:
        source = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio.get("path")
        try:
            samples, sample_rate = sf.read(source, always_2d=False, dtype="float32")
        except Exception:
            samples, sample_rate = librosa.load(source, sr=None, mono=False)

    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    if sample_rate != target_rate:
        samples = librosa.resample(samples.astype(np.float32), orig_sr=sample_rate, target_sr=target_rate)
        sample_rate = target_rate

    return {"array": samples.astype(np.float32, copy=False), "sampling_rate": sample_rate}


def transcribe(asr, model_name: str, audio: dict[str, Any], language: str | None) -> str:
    decoded = decode_audio(audio)
    processor = asr["processor"]
    model = asr["model"]
    device = asr["device"]

    inputs = processor(
        decoded["array"],
        sampling_rate=decoded["sampling_rate"],
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        if asr["kind"] == "seq2seq":
            generate_kwargs = {"task": "transcribe"}
            if language:
                generate_kwargs["language"] = language
            predicted_ids = model.generate(**inputs, **generate_kwargs)
            return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        logits = model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return processor.batch_decode(predicted_ids)[0].strip()


def evaluate_model_on_dataset(model_name: str, spec: DatasetSpec, max_samples: int) -> dict[str, Any]:
    asr = make_asr_pipeline(model_name)
    examples = load_examples(spec, max_samples)
    references: list[str] = []
    predictions: list[str] = []
    latencies: list[float] = []

    for example in examples:
        reference = normalize_text(str(example.get(spec.text_column, "")))
        if not reference:
            continue

        started = time.perf_counter()
        prediction = transcribe(asr, model_name, example[spec.audio_column], spec.language)
        latencies.append(time.perf_counter() - started)

        references.append(reference)
        predictions.append(normalize_text(prediction))

    if not references:
        raise ValueError(f"No usable references found for {spec.key}")

    wer_score = 100 * wer(references, predictions)
    cer_score = 100 * cer(references, predictions)
    word_accuracy = max(0.0, 100.0 - wer_score)

    return {
        "model": model_name,
        "dataset": spec.key,
        "dataset_name": spec.name,
        "dataset_config": spec.config,
        "split": spec.split,
        "samples": len(references),
        "wer_percent": round(wer_score, 2),
        "cer_percent": round(cer_score, 2),
        "word_accuracy_percent": round(word_accuracy, 2),
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def write_outputs(results: list[dict[str, Any]], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"speech_benchmark_{stamp}.json"
    csv_path = output_dir / f"speech_benchmark_{stamp}.csv"
    md_path = output_dir / f"speech_benchmark_{stamp}.md"

    payload = {
        "created_at_utc": stamp,
        "metric_note": "word_accuracy_percent is max(0, 100 - WER%). WER/CER are the primary ASR metrics.",
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = list(results[0].keys()) if results else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    lines = [
        "# Speech Benchmark Results",
        "",
        "Word accuracy is `max(0, 100 - WER%)`. WER/CER remain the primary ASR metrics.",
        "",
        "| Model | Dataset | Samples | WER % | Word Accuracy % | CER % | Avg Latency sec | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        lines.append(
            "| {model} | {dataset} | {samples} | {wer_percent} | {word_accuracy_percent} | "
            "{cer_percent} | {avg_latency_sec} | {device} |".format(**row)
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark lightweight ASR models on small speech datasets.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--datasets", nargs="+", default=["librispeech_dummy", "minds14_en_us"])
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--output-dir", default="backend/evaluation/results")
    return parser.parse_args()


def main():
    args = parse_args()
    selected_datasets = [DEFAULT_DATASETS[key] for key in args.datasets]
    results: list[dict[str, Any]] = []

    for model_name in args.models:
        for spec in selected_datasets:
            print(f"Benchmarking {model_name} on {spec.key} ({args.max_samples} samples)...", flush=True)
            results.append(evaluate_model_on_dataset(model_name, spec, args.max_samples))

    paths = write_outputs(results, Path(args.output_dir))
    print(json.dumps({"results": results, "outputs": {k: str(v) for k, v in paths.items()}}, indent=2))


if __name__ == "__main__":
    main()
