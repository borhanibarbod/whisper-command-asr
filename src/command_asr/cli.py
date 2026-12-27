"""Compare aligned transcripts or transcribe audio with local CTranslate2 models."""

import argparse
import json
from pathlib import Path

from .metrics import evaluate


def transcribe(audio, model, device):
    if not audio.is_file() or not all(
        (model / name).is_file()
        for name in (
            "model.bin",
            "tokenizer.json",
            "config.json",
            "preprocessor_config.json",
        )
    ):
        raise ValueError(
            "Provide an audio file and an extracted CTranslate2 model directory"
        )
    from faster_whisper import WhisperModel

    engine = WhisperModel(
        str(model),
        device=device,
        local_files_only=True,
        compute_type="int8" if device == "cpu" else "float16",
    )
    segments, _ = engine.transcribe(
        str(audio),
        language="en",
        beam_size=1,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def main():
    parser = argparse.ArgumentParser(prog="command-asr")
    commands = parser.add_subparsers(required=True, dest="action")
    score = commands.add_parser("score", help="Evaluate paired JSON Lines predictions")
    score.add_argument("pairs", type=Path)
    score.add_argument("--corpus", choices=["SLURP", "EdAcc"], default="SLURP")
    infer = commands.add_parser(
        "transcribe", help="Decode an English audio file locally"
    )
    infer.add_argument("audio", type=Path)
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    try:
        if args.action == "score":
            with args.pairs.open(encoding="utf-8-sig") as stream:
                result = evaluate(
                    (json.loads(line) for line in stream if line.strip()), args.corpus
                )
            print(json.dumps(result, indent=2))
        else:
            print(transcribe(args.audio, args.model, args.device))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
