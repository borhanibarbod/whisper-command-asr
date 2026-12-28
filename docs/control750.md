# Control750

I fine-tuned Whisper for short English commands in [Voice Action Desktop](https://github.com/Vantage-AILabs/Voice-Action-Desktop). Control750 transcribes speech locally. The desktop app handles permissions and decides how to act on the transcript.

## Choose a download

[Get the model files](https://github.com/borhanibarbod/whisper-command-asr/releases/tag/control750-v1.0.0)

- **For transcription**, use `Control750-CT2-FP16-9b107311dd8a.zip`. It includes the complete CTranslate2 model and two sample recordings. [Run the first example](../README.md#try-it-on-your-computer).
- **For fine-tuning**, use `best-adapter.zip`. Extract it and load the folder containing `adapter_config.json` with PEFT and the [original Whisper model](https://huggingface.co/openai/whisper-large-v3-turbo). The configuration specifies the exact base revision.

## Training

I applied LoRA to the query and value projections with rank 8, alpha 16 and dropout 0.05. I selected step 750 based on development results. Training stopped at step 1,500.

I exported the merged model in FP16 using Transformers 5.22.0, PEFT 0.21.2 and CTranslate2 4.8.5. The CLI uses INT8 on CPU and FP16 on CUDA.

## Accuracy

Fine-tuning reduced word errors by 6,229 on SLURP commands. On EdAcc conversations, it added 3,255 errors. For conversational audio, I’d start with the original Whisper model.

[Evaluation results](../README.md#how-fine-tuning-affected-accuracy) · [Scoring method](study.md)

## Check your installation

Run the second recording from the repository root.

```sh
command-asr transcribe models/whisper-ct2/fixtures/1.wav --model models/whisper-ct2
```

Compare the transcript with the reference in `export-metadata.json`. Both clips were also tested on Windows with an RTX 3070 Ti Laptop GPU.

If PyAV reports an unexpected `metadata_errors` argument, install the versions in `pyproject.toml` with `python -m pip install ".[inference]"`.

<details>
<summary>Verify the downloads with SHA-256</summary>

Compare the output of `Get-FileHash -Algorithm SHA256 .\*.zip` in PowerShell or `sha256sum *.zip` on Linux with these values.

```text
919c8ee07873dd08aac843d3640af76a7de739020563010b568468f202837a44  Control750-CT2-FP16-9b107311dd8a.zip
fc0f9e57e7ae3c0673fd21221805534c45b8a18a92fbedd78c5371d62b6479d2  best-adapter.zip
6047bd996907ca408f4415dee1d1056b9f34a2397958f74d2fec597a6abc7ebe  model.bin
17bf2702970a6502e99d19d26b1b99554e27ec334e6b274ca8db74899ce87fa9  adapter_model.safetensors
```

</details>

## Credits

I developed the speech recognizer as part of a joint project with Amirhossein Beigi and Mansoureh Fahimi. [Whisper license](https://github.com/openai/whisper/blob/main/LICENSE)

The [repository's MIT license](../LICENSE) applies to its original source code and documentation, not the model downloads. [License scope](../LICENSE_SCOPE.md)
