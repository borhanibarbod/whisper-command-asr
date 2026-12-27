# Whisper for English voice commands

How much does adapting Whisper to short commands help when speakers switch to conversation?

I fine-tuned Whisper Large V3 Turbo for [Voice Action Desktop](https://github.com/Vantage-AILabs/Voice-Action-Desktop). The adapted model made 6,229 fewer word errors on SLURP and 3,255 more on EdAcc. That trade-off is why I report the two evaluations separately.

| Test set | Recordings | Frozen Turbo WER | Control750 WER | Change |
| --- | ---: | ---: | ---: | ---: |
| SLURP · spoken commands | 13,078 | 17.67% | **10.39%** | −7.28 pp |
| EdAcc · conversational speech | 9,228 | **23.46%** | 25.45% | +1.99 pp |

![Word error rate on SLURP and EdAcc for frozen Turbo and Control750](assets/wer.svg)

Lower word error rate (WER) is better. These are the original Voice Action research results. EdAcc uses the project's marker-filtered scoring protocol. [Methods and limitations](docs/study.md) · [Raw totals](examples/results.csv)

## Score a pair of systems

Use Python 3.11 or 3.12 in a virtual environment. The scoring command needs no model, GPU or additional runtime packages.

```sh
python -m pip install .
command-asr score examples/pairs.jsonl
```

The three illustrative commands yield 3 word errors for the baseline and 1 for the adapted recognizer over 8 reference words. Replace the examples with your own predictions, one JSON object per recording.

```json
{"id":"1","reference":"Open calculator","baseline":"open calendar","adapted":"open calculator","entities":["calculator"]}
```

Use `--corpus EdAcc` for prefiltered conversational transcripts. Output includes corpus WER, character error rate (CER), edit counts and the WER difference in percentage points. For SLURP, optional entities measure literal phrase coverage.

## Transcribe a recording locally

```sh
python -m pip install ".[inference]"
command-asr transcribe command.wav --model models/whisper-ct2
```

Supply a trusted CTranslate2 Whisper directory with model.bin, config.json, tokenizer.json and preprocessor_config.json. The default is CPU INT8. Pass `--device cuda` for CUDA FP16. The CLI returns text and does not execute commands.

[Train a LoRA adapter and export it](docs/training.md) · [Run the tests](tests/test_commands.py)

## Desktop application

Our team used the recognizer in [Voice Action Desktop](https://github.com/Vantage-AILabs/Voice-Action-Desktop). The Windows application checks the proposed target and permissions before acting. I led speech recognition and worked on Windows integration and packaging.

![Voice Action Desktop 1.0.3 showing the microphone, typed input and six quick commands](assets/desktop.png)

The screenshot shows the 1.0.3 research interface. The [release inventory](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/docs/RELEASE_NOTES_1.0.5.md) distinguishes the 1.0.5 source from the earlier online installer. See [Windows releases](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases) for available downloads. The offline editions use CPU inference in Lite and add Qwen for compatible NVIDIA systems in Full.

## Credits

The experiments were part of a joint project with Amirhossein Beigi and Mansoureh Fahimi. See [team contributions](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/CONTRIBUTORS.md) and the [original ASR integration record](https://github.com/Vantage-AILabs/Voice-Action-Desktop/commit/b7eb071c5f515214d6370e46dac7b552bc60d787). This repository contains code and aggregate results. It does not distribute recordings, trained weights or Windows installers.
