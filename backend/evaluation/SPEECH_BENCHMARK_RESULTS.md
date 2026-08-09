# Speech Benchmark Results

Benchmarked on CPU with `backend/evaluation/benchmark_speech.py`.

Command:

```bash
python backend/evaluation/benchmark_speech.py --models openai/whisper-tiny facebook/wav2vec2-base-960h --datasets librispeech_dummy minds14_en_us --max-samples 8
```

Word accuracy is `max(0, 100 - WER%)`. WER and CER are the primary ASR metrics.

| Model | Dataset | Samples | WER % | Word Accuracy % | CER % | Avg Latency sec |
|---|---:|---:|---:|---:|---:|---:|
| openai/whisper-tiny | LibriSpeech ASR dummy clean validation | 8 | 11.50 | 88.50 | 5.09 | 1.066 |
| openai/whisper-tiny | PolyAI MINDS-14 en-US train | 8 | 54.47 | 45.53 | 45.89 | 2.867 |
| facebook/wav2vec2-base-960h | LibriSpeech ASR dummy clean validation | 8 | 6.50 | 93.50 | 2.45 | 1.562 |
| facebook/wav2vec2-base-960h | PolyAI MINDS-14 en-US train | 8 | 57.72 | 42.28 | 46.98 | 1.986 |

Notes:

- These are compact smoke benchmarks, not final production claims.
- The clean LibriSpeech slice shows baseline ASR strength.
- The MINDS-14 slice shows a realistic failure mode: customer-service style speech is harder without domain fine-tuning.
- The next improvement target is fine-tuning Whisper/wav2vec2 on domain-specific, accented, noisy, and multilingual speech before re-running WER/CER.
