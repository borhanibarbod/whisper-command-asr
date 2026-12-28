# Control750 model card

Control750 transcribes short English voice commands on local hardware. It is the speech recognizer from the Voice Action Desktop project. Its output is a transcript. A separate system must interpret the request and decide whether to act.

## Which file should I download?

| [Release files](https://github.com/borhanibarbod/whisper-command-asr/releases/tag/control750-v1.0.0) | Use |
| --- | --- |
| `Control750-CT2-FP16-9b107311dd8a.zip` (1.51 GiB) | Run inference with faster-whisper. Includes the merged model and tokenizer. |
| `best-adapter.zip` (6.46 MiB) | Inspect or reuse the PEFT adapter with the exact Whisper revision below. No optimizer or training state is included. |

The two archives are alternatives. The CT2 model already incorporates the adapter.

## Run the model

Use Python 3.11 in a virtual environment. Extract the CT2 archive and put the directory containing `model.bin`, `config.json`, `tokenizer.json` and `preprocessor_config.json` at `models/whisper-ct2`. Put a short English recording at `command.wav`. From the repository root:

```sh
python -m pip install ".[inference]"
command-asr transcribe command.wav --model models/whisper-ct2
```

To try the two bundled development clips without recording audio, run:

```sh
command-asr transcribe models/whisper-ct2/fixtures/0.wav --model models/whisper-ct2
command-asr transcribe models/whisper-ct2/fixtures/1.wav --model models/whisper-ct2
```

The reference transcripts are in `export-metadata.json`. These clips check the installation and are excluded from any accuracy claim here. If PyAV reports an unexpected `metadata_errors` argument, check that the active environment uses the pinned `av==16.0.1` with `faster-whisper==1.2.1`.

The CLI uses CPU INT8 by default. Add `--device cuda` on a compatible NVIDIA setup for FP16 inference. Running the command prints text and performs no desktop action.

## Training and selection

The base is [openai/whisper-large-v3-turbo at 41f01f3](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). LoRA targets the query and value projections (`q_proj`, `v_proj`) with rank 8, alpha 16 and dropout 0.05. The adapter stores 1,638,400 FP32 parameters across 160 tensors. Development performance favored step 750. Training stopped at step 1,500.

For adapter reuse, extract `best-adapter.zip` and load the directory containing `adapter_config.json` with PEFT against the pinned base. The original export used Transformers 5.22.0, PEFT 0.21.2 and CTranslate2 4.8.5. The [training example](training.md) uses a different environment. Use the CT2 archive to run the published export directly.

## Where it helps

| Original evaluation | Recordings | Base WER | Control750 WER |
| --- | ---: | ---: | ---: |
| SLURP English commands | 13,078 | 17.67% | 10.39% |
| EdAcc conversational English | 9,228 | 23.46% | 25.45% |

On SLURP, the adapted system made 6,229 fewer word errors. On EdAcc it made 3,255 more. For meetings, lectures or long conversations, compare with unadapted Whisper on representative recordings before choosing a model. The [study](study.md) explains transcript normalization and the EdAcc marker filter. These results do not measure desktop action success or guarantee identical decoding across runtimes.

The [integration record](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/docs/ASR_CONTROL750_HANDOFF.md) documents a separate CUDA FP16 smoke test on an RTX 3070 Ti Laptop GPU. Two development recordings matched CPU export text across three repetitions each. No accuracy estimate is inferred from those checks.

## File integrity

Compare the output of `Get-FileHash -Algorithm SHA256 .\*.zip` in PowerShell or `sha256sum *.zip` on Linux with these values.

```text
919c8ee07873dd08aac843d3640af76a7de739020563010b568468f202837a44  Control750-CT2-FP16-9b107311dd8a.zip
4d50003ea64e7177c1d19adf097f4f1cb6f8bee2fb20da3456973c9c36557a78  best-adapter.zip
6047bd996907ca408f4415dee1d1056b9f34a2397958f74d2fec597a6abc7ebe  model.bin
17bf2702970a6502e99d19d26b1b99554e27ec334e6b274ca8db74899ce87fa9  adapter_model.safetensors
```

## Attribution

Barbod Borhani adapted Whisper for [Voice Action Desktop](https://github.com/Vantage-AILabs/Voice-Action-Desktop), a joint project with Amirhossein Beigi and Mansoureh Fahimi. See the [Whisper license](https://github.com/openai/whisper/blob/main/LICENSE) for upstream terms. The release contains no training recordings. Dataset terms apply separately.
