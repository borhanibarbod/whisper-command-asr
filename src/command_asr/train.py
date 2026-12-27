"""Run a local LoRA experiment on short, labelled English commands."""

import argparse
import json
import random
from pathlib import Path


def batches(manifest, seed):
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("No training examples")
    rng = random.Random(seed)
    while True:
        rng.shuffle(rows)
        for row in rows:
            if not row["text"].strip():
                raise ValueError("Missing transcript")
            yield manifest.parent / row["audio"], row["text"]


def train(base, manifest, output, steps, accumulation, interval):
    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if min(steps, accumulation, interval) < 1:
        raise ValueError("All step counts must be positive")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(17)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(
        base, local_files_only=True, language="english", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(base, local_files_only=True)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        ),
    )
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    rows = batches(manifest, 17)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accumulation):
            path, text = next(rows)
            audio, rate = sf.read(path, dtype="float32")
            if audio.ndim != 1 or rate != 16000 or not 0 < len(audio) <= 480000:
                raise ValueError(f"Expected mono 16 kHz audio up to 30 seconds: {path}")
            x = processor.feature_extractor(
                audio, sampling_rate=rate, return_tensors="pt"
            ).input_features
            y = processor.tokenizer(text, return_tensors="pt").input_ids
            if y[0, 0].item() == model.config.decoder_start_token_id:
                y = y[:, 1:]
            if y.size(1) > model.config.max_target_positions:
                raise ValueError(f"Transcript too long: {path}")
            loss = (
                model(input_features=x.to(device), labels=y.to(device)).loss
                / accumulation
            )
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        print(json.dumps({"step": step, "loss": total}))
        if step % interval == 0 or step == steps:
            model.save_pretrained(output / f"step-{step}", safe_serialization=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=250)
    args = parser.parse_args()
    train(
        args.base,
        args.manifest,
        args.output,
        args.steps,
        args.accumulation,
        args.save_every,
    )


if __name__ == "__main__":
    main()
