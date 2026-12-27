# Local LoRA experiment

This is a portable training example for a new dataset. The original study used a separate sampling schedule and development checks. An adapter trained for 750 updates on other recordings will differ from Control750.

Use an English-capable Hugging Face Whisper checkpoint saved locally, including its tokenizer and feature extractor. Prepare a UTF-8 JSON Lines file. Audio paths are relative to the manifest. Use mono 16 kHz recordings of up to 30 seconds.

```json
{"audio":"audio/001.wav","text":"Open calculator"}
{"audio":"audio/002.wav","text":"Find the report"}
```

Keep validation speakers and evaluation recordings outside the training manifest. In a fresh environment with enough memory for the base model, run a single update first.

```sh
python -m pip install ".[train,export,inference]"
python -m command_asr.train models/base data/train.jsonl runs/check --steps 1 --accumulation 1
python -m command_asr.export models/base runs/check/step-1 models/check-ct2
command-asr transcribe data/held-out.wav --model models/check-ct2
```

Training uses English transcription prefixes, seed 17, AdamW at 0.0001, gradient clipping at 1.0 and LoRA on q_proj and v_proj with rank 8, alpha 16 and dropout 0.05. The default update accumulates 16 single examples. The trainer saves adapters every 250 updates and on the last update. Use a new output directory for each run.

Choose checkpoints on development data before evaluating the test set. Export merges the adapter into the matching base model using a temporary directory. Allow disk space for both a merged model and its converted copy. The CPU export uses INT8 by default. Pass `--quantization float16` for a GPU export. Keep the same decoding options when comparing systems.
