"""Merge a local Whisper LoRA adapter and convert the result to CTranslate2."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def convert(base, adapter, output, quantization):
    from ctranslate2.converters import TransformersConverter
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if output.exists():
        raise FileExistsError(output)
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Expected a local safetensors adapter")
    model = WhisperForConditionalGeneration.from_pretrained(base, local_files_only=True)
    processor = WhisperProcessor.from_pretrained(base, local_files_only=True)
    merged = PeftModel.from_pretrained(
        model, str(adapter), local_files_only=True
    ).merge_and_unload(safe_merge=True)
    with TemporaryDirectory() as tmp:
        merged.save_pretrained(tmp)
        processor.save_pretrained(tmp)
        TransformersConverter(
            tmp, copy_files=["tokenizer.json", "preprocessor_config.json"]
        ).convert(str(output), quantization=quantization)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["base", "adapter", "output"]:
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--quantization", choices=["int8", "float16", "float32"], default="int8"
    )
    convert(**vars(parser.parse_args()))
