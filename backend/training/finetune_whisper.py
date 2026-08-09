import io
from dataclasses import dataclass, field
from typing import Any

import evaluate
import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers import (
    HfArgumentParser,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="openai/whisper-tiny",
        metadata={"help": "HuggingFace model id or local fine-tuned checkpoint path."},
    )
    language: str = field(
        default="english",
        metadata={"help": "Whisper language prompt, such as english or hindi."},
    )
    task: str = field(
        default="transcribe",
        metadata={"help": "Whisper task: transcribe or translate."},
    )


@dataclass
class DataTrainingArguments:
    dataset_name: str = field(
        default="hf-internal-testing/librispeech_asr_dummy",
        metadata={"help": "Dataset name loadable by datasets.load_dataset."},
    )
    dataset_config_name: str | None = field(
        default="clean",
        metadata={"help": "Optional dataset config/subset name."},
    )
    train_split_name: str = field(
        default="validation",
        metadata={"help": "Dataset split used for training."},
    )
    eval_split_name: str | None = field(
        default="validation",
        metadata={"help": "Dataset split used for evaluation. Leave empty to skip eval."},
    )
    audio_column_name: str = field(
        default="audio",
        metadata={"help": "Column containing audio data."},
    )
    text_column_name: str = field(
        default="text",
        metadata={"help": "Column containing transcripts."},
    )
    max_train_samples: int | None = field(
        default=None,
        metadata={"help": "Optional cap for quick smoke-test fine-tunes."},
    )
    max_eval_samples: int | None = field(
        default=None,
        metadata={"help": "Optional cap for quick smoke-test evaluation."},
    )


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def _load_split(data_args: DataTrainingArguments, split: str):
    config = data_args.dataset_config_name or None
    dataset = load_dataset(data_args.dataset_name, config, split=split)
    return dataset.cast_column(data_args.audio_column_name, Audio(sampling_rate=16000, decode=False))


def _decode_audio(audio: dict[str, Any], target_rate: int = 16000) -> dict[str, Any]:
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


def _prepare_dataset(batch, processor: WhisperProcessor, data_args: DataTrainingArguments):
    audio = _decode_audio(batch[data_args.audio_column_name])
    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]
    batch["labels"] = processor.tokenizer(str(batch[data_args.text_column_name])).input_ids
    return batch


def _prepare_split(dataset, processor: WhisperProcessor, data_args: DataTrainingArguments, max_samples: int | None):
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    return dataset.map(
        lambda batch: _prepare_dataset(batch, processor, data_args),
        remove_columns=dataset.column_names,
        num_proc=1,
        desc="Preparing speech examples",
    )


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.output_dir == "trainer_output":
        training_args.output_dir = "speech_models/finetuned-whisper-tiny"

    processor = WhisperProcessor.from_pretrained(
        model_args.model_name_or_path,
        language=model_args.language,
        task=model_args.task,
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_args.model_name_or_path)
    model.generation_config.language = model_args.language
    model.generation_config.task = model_args.task
    model.generation_config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    train_dataset = _prepare_split(
        _load_split(data_args, data_args.train_split_name),
        processor,
        data_args,
        data_args.max_train_samples,
    )
    eval_dataset = None
    if data_args.eval_split_name:
        eval_dataset = _prepare_split(
            _load_split(data_args, data_args.eval_split_name),
            processor,
            data_args,
            data_args.max_eval_samples,
        )

    wer = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": 100 * wer.compute(predictions=pred_str, references=label_str)}

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
        tokenizer=processor.feature_extractor,
        compute_metrics=compute_metrics if training_args.predict_with_generate else None,
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    print(f"Saved fine-tuned Whisper checkpoint to {training_args.output_dir}")


if __name__ == "__main__":
    main()
