import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from command_asr.cli import transcribe
from command_asr.metrics import distance, evaluate, normalize
from command_asr.train import batches

ROOT = Path(__file__).resolve().parents[1]
ROW = {"id": "A", "reference": "Open app", "baseline": "open", "adapted": "open app"}


class Tests(unittest.TestCase):
    def test_totals(self):
        rows = [
            json.loads(s)
            for s in (ROOT / "examples/pairs.jsonl").read_text().splitlines()
        ]
        data = evaluate(rows, "SLURP")
        self.assertEqual(data["baseline"]["wer"], 3 / 8)
        self.assertEqual(data["adapted"]["wer"], 1 / 8)
        self.assertEqual(data["delta_wer_pp"], -25)
        self.assertEqual(data["baseline"]["entity_miss_rate"], 0.5)

    def test_rates(self):
        with (ROOT / "examples/results.csv").open() as f:
            for row, expected in zip(
                csv.DictReader(f), [(17.67, 10.39), (23.46, 25.45)], strict=True
            ):
                rates = tuple(
                    round(100 * int(row[key]) / int(row["reference_words"]), 2)
                    for key in ["baseline_edits", "adapted_edits"]
                )
                self.assertEqual(rates, expected)

    def test_empty_reference_keeps_insertions(self):
        out = evaluate(
            [ROW, dict(ROW, id="B", reference="<noise>", adapted="extra")], "EdAcc"
        )
        self.assertEqual(out["adapted"]["wer"], 0.5)
        self.assertEqual(out["adapted"]["empty_reference"], 1)
        self.assertEqual(out["adapted"]["cer"], 5 / 8)

    def test_normalization(self):
        self.assertEqual(normalize("Open FILE.txt!", "SLURP"), ["open", "file", "txt"])
        self.assertEqual(normalize("<music> Hi!", "EdAcc"), ["hi"])

    def test_invalid(self):
        for bad in [
            [],
            [ROW, ROW],
            [{}],
            [dict(ROW, reference="")],
            [dict(ROW, entities="abc")],
            [dict(ROW, id="   ")],
        ]:
            with self.assertRaises(ValueError):
                evaluate(bad, "SLURP")

    def test_distance(self):
        self.assertEqual(distance("kitten", "sitting"), 3)
        self.assertEqual(distance("", "abc"), 3)

    def test_local_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            with self.assertRaises(ValueError):
                transcribe(p / "a.wav", p, "cpu")
            for f in [
                "a.wav",
                "model.bin",
                "tokenizer.json",
                "config.json",
                "preprocessor_config.json",
            ]:
                (p / f).touch()
            ctor = Mock()
            ctor.return_value.transcribe.return_value = (
                [SimpleNamespace(text=" open"), SimpleNamespace(text=" file")],
                None,
            )
            with patch.dict(
                "sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=ctor)}
            ):
                self.assertEqual(transcribe(p / "a.wav", p, "cpu"), "open file")
            self.assertTrue(ctor.call_args.kwargs["local_files_only"])

    def test_manifest_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "train.jsonl"
            p.write_text('{"audio":"one.wav","text":"open"}')
            self.assertEqual(next(batches(p, 17)), (p.parent / "one.wav", "open"))
