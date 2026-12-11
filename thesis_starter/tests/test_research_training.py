from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from thesis_starter.research import training
from thesis_starter.research.synthetic_smoke import CATALOGUE, create_tiny_base, run_smoke, visits


class TrainingSettingsTests(unittest.TestCase):
    def test_invalid_protocol_values_fail_before_loading_a_model(self):
        for values in ({"gradient_accumulation": 0}, {"max_epochs_mixed": True},
                       {"decode": "sample"}, {"context_tokens": 128, "answer_tokens": 128},
                       {"learning_rate": float("nan")}, {"lora_dropout": 1.0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                training.SFTSettings(**values)


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "peft", "transformers")),
                     "Local ML environment is required for tiny Qwen integration tests")
class TinyLoRATests(unittest.TestCase):
    def test_overfit_save_and_reload_in_new_process(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "synthetic"
            run_smoke(output)
            result = json.loads((output / "metrics.json").read_text("utf-8"))
            self.assertTrue(result["fresh_process_predictions_match"])
            self.assertEqual(result["validation_scores"]["averages"], {"jaccard": 1., "f1": 1.})
            checkpoint = output / "run" / "checkpoints" / f"epoch-{result['best_epoch']}"
            self.assertTrue((checkpoint / "adapter_model.safetensors").is_file())
            self.assertFalse((checkpoint / "model.safetensors").exists())

    def test_interrupted_epoch_replays_deterministically(self):
        import torch

        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            create_tiny_base(base, 17)
            # Three micro-batches per epoch include a partial final accumulation.
            s = training.SFTSettings(device="cpu", context_tokens=160, answer_tokens=8, micro_batch=2,
                                     gradient_accumulation=2, max_epochs_mixed=2, learning_rate=.005,
                                     gradient_checkpointing=True, lora_dropout=.1, predict_batch=2)
            args = (CATALOGUE, visits("train", 3), visits("val", 1), s, 17)
            reference = training.fit(base, root / "reference", *args)
            validate = training._validate
            calls = 0

            def interrupt(*inputs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("Synthetic failure before epoch commit")
                return validate(*inputs)

            target = root / "resume"
            with patch.object(training, "_validate", interrupt), self.assertRaisesRegex(RuntimeError, "Synthetic"):
                training.fit(base, target, *args)
            self.assertTrue((target / "checkpoints/epoch-1/resume.pt").is_file())
            self.assertFalse((target / "best.json").exists())
            with self.assertRaisesRegex(ValueError, "differ"):
                training.fit(base, target, *args[:-1], 99)
            actual = training.fit(base, target, *args)
            self.assertEqual(actual["optimizer_steps"], 4)
            self.assertEqual(actual["exposures"], 12)
            self.assertEqual(actual["best"], {**actual["best"], "epoch": reference["best"]["epoch"]})
            for a, b in zip(actual["history"], reference["history"], strict=True):
                self.assertEqual(a["train"]["loss"], b["train"]["loss"])
                self.assertEqual(a["validation"]["predictions_sha256"], b["validation"]["predictions_sha256"])
            with self.assertRaisesRegex(FileExistsError, "already complete"):
                training.fit(base, target, *args)
