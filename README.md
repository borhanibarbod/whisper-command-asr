# Whisper for English voice commands

I fine-tuned Whisper large-v3-turbo to recognize short English commands in [Voice Action Desktop](https://github.com/Vantage-AILabs/Voice-Action-Desktop). I used the checkpoint from step 750, **Control750**.

On SLURP, fine-tuning reduced the word error rate from **17.67% to 10.39%**. On conversational speech, the original Whisper model performed better.

[Download Control750 (1.51 GiB)](https://github.com/borhanibarbod/whisper-command-asr/releases/download/control750-v1.0.0/Control750-CT2-FP16-9b107311dd8a.zip) · [LoRA adapter (6.46 MiB)](https://github.com/borhanibarbod/whisper-command-asr/releases/download/control750-v1.0.0/best-adapter.zip) · [Model card and checksums](docs/control750.md)

**Want the Windows app instead?** [Download Voice Action Desktop 1.0.5 — Lite or Full](https://github.com/borhanibarbod/whisper-command-asr/releases/tag/windows-v1.0.5-offline). Both editions include Control750.

## Try it on your computer

Download the Control750 ZIP and extract it to `models/whisper-ct2`. The folder should contain `model.bin`. The ZIP already includes the fine-tuned weights.

From the repository root, run these commands in a Python 3.11 or 3.12 virtual environment. The sample recording comes with the model.

```sh
python -m pip install ".[inference]"
command-asr transcribe models/whisper-ct2/fixtures/0.wav --model models/whisper-ct2
```

Replace the WAV path with your own recording to try another command. The CLI prints the transcript. It runs on CPU by default. Add `--device cuda` to use a compatible NVIDIA GPU.

## How fine-tuning affected accuracy

I compared both models on the same recordings in each dataset. A lower word error rate (WER) means fewer transcription errors.

| Test set | Recordings | Whisper WER | Control750 WER | Change |
| --- | ---: | ---: | ---: | ---: |
| SLURP · spoken commands | 13,078 | 17.67% | **10.39%** | −7.28 pp |
| EdAcc · conversational speech | 9,228 | **23.46%** | 25.45% | +1.99 pp |

![Word error rate on SLURP and EdAcc for frozen Turbo and Control750](assets/wer.svg)

[Scoring method](docs/study.md) · [Raw totals](examples/results.csv) · [Train a LoRA adapter and export it](docs/training.md)

## Compare your own transcripts

Each line in `examples/pairs.jsonl` contains a reference transcript and two predictions for the same recording.

```json
{"id":"1","reference":"Open calculator","baseline":"open calendar","adapted":"open calculator","entities":["calculator"]}
```

After installing the package, run the scorer on the example file.

```sh
command-asr score examples/pairs.jsonl
```

Across the three examples, the baseline makes three word errors and the adapted model makes one. You can run this comparison without downloading either model.

## Voice Action Desktop

I led the speech recognition work and helped integrate the model into our Windows app. The app checks the target and permissions before it acts on a command.

![Voice Action Desktop 1.0.3 showing the microphone, typed input and six quick commands](assets/desktop.png)

[Watch the 1.0.3 demo](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/docs/DEMO.md) · [Download Windows 1.0.5](https://github.com/borhanibarbod/whisper-command-asr/releases/tag/windows-v1.0.5-offline) · [Installation guide](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/docs/RELEASE_NOTES_1.0.5.md)

I built Voice Action Desktop with Amirhossein Beigi and Mansoureh Fahimi. [Team contributions](https://github.com/Vantage-AILabs/Voice-Action-Desktop/blob/main/CONTRIBUTORS.md)

## License

Original code and documentation I own are licensed under [MIT](LICENSE). Models, data and the Windows app retain their own terms. [License scope](LICENSE_SCOPE.md)
