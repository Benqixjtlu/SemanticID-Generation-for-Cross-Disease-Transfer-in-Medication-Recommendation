import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from thesis_starter.data import Visit
from thesis_starter.research import runs
from thesis_starter.research.__main__ import main
from thesis_starter.research.artifacts import digest, file_hash, read_json, single_writer, write_json
from thesis_starter.research.records import Case, load_split, score_rows


class ResearchRunTests(unittest.TestCase):
    def test_blind_view_reads_only_identifiers_and_text(self):
        source = {"patient_id": "p", "visit_id": "v", "text": "出院诊断：乙病\n现病史：平稳"}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "test.jsonl"
            for row in (source, {**source, "labels": ["药甲"]}, {**source, "labels": None}):
                path.write_text(json.dumps(row) + "\n", encoding="utf-8-sig")
                blind = load_split(folder, "test", blind=True)
                self.assertEqual(blind, [Case(**source)])
                self.assertEqual(set(vars(blind[0])), {"patient_id", "visit_id", "text"})
            labelled = {**source, "labels": [], "primary_diagnosis": "", "diagnoses": ["乙病"]}
            path.write_text(json.dumps(labelled) + "\n", encoding="utf-8-sig")
            visit, = load_split(folder, "test")
            self.assertEqual((visit.primary_diagnosis, visit.secondary_diagnoses), ("", ("乙病",)))

    def test_scorer_matches_visits_counts_truncation_and_separates_hidden_gold(self):
        # Two labelled visits for one patient, plus a hidden visit for another patient.
        visits = [Visit("p1", "a", "", "", frozenset({"甲", "丙"})),
                  Visit("p1", "b", "", "", frozenset()), Visit("p2", "c", "", "", None)]
        rows = [self.prediction("p1", "a", ["乙", "丙", "丁"], status="truncated", finish_reason="length"),
                self.prediction("p1", "b", []),
                self.prediction("p2", "c", [], status="truncated", finish_reason="length")]
        forward = self.score(visits, rows)
        self.assertEqual(forward, self.score(visits, list(reversed(rows))))
        self.assertEqual((forward["n_patients"], forward["n_visits"], forward["n_missing_gold"]), (1, 2, 1))
        self.assertEqual((forward["truncated"], forward["n_both_empty"], forward["empty_predictions"]), (1, 1, 1))
        self.assertEqual(forward["prediction_coverage"], 1)
        self.assertAlmostEqual(forward["jaccard"], (1/4 + 1) / 2)
        self.assertAlmostEqual(forward["f1"], (2/5 + 1) / 2)

    def test_scorer_rejects_coverage_metadata_and_malformed_results(self):
        v = Visit("p", "v", "", "", frozenset({"甲"}))
        row = self.prediction("p", "v", ["甲"])
        for rows in ([], [row, row], [row, {**row, "visit_id": "extra"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.score([v], rows)
        for updates in ({"patient_id": "other"}, {"run_id": "other"}, {"source_namespace": "phase_a"},
                        {"split": "train"}, {"arm": "other"}, {"model_seed": 18},
                        {"schema_version": True}, {"model_seed": 17.0},
                        {"status": "failed"}, {"status": "truncated"}, {"predicted_names": ["非法"]},
                        {"predicted_names": ["甲", "甲"]}, {"predicted_names": ["乙", "甲"]}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.score([v], [{**row, **updates}])
        with self.assertRaisesRegex(ValueError, "missing=1, extra=1, duplicates=1"):
            wrong_visit = {**row, "visit_id": "extra"}
            self.score([v], [wrong_visit, wrong_visit])

    def test_same_run_excludes_concurrent_writers_and_releases_after_failure(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "mixed-smoke"
            with self.assertRaises(InterruptedError):
                with single_writer(folder):
                    with self.assertRaises(RuntimeError):
                        with single_writer(folder):
                            self.fail("A second writer acquired the same run")
                    raise InterruptedError
            with single_writer(folder):
                self.assertTrue(folder.is_dir())

    def test_cli_smoke_retry_and_score_from_disk_without_model(self):
        # Mock the heavyweight backend. Exercise actual TOML parsing, CLI dispatch,
        # blind projection, checkpoint binding, interrupted publication and re-score.
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            prepared = root / runs.FIXED_PREPARE_ID
            prepared.mkdir()
            catalogue_file = root / "catalogue.json"
            write_json(catalogue_file, ["甲", "乙"])
            config = root / "config.toml"
            config.write_text(f'''schema_version = 1
project_root = "."
prepare_dir = "{prepared.name}"
catalogue_file = "catalogue.json"
work_root = "work"
model_lock = "models.lock.json"
[sft]
device = "cpu"
''', encoding="utf-8")
            data = {}
            for split in ("train", "validation"):
                data[split] = [dict(patient_id=split + str(i), visit_id=split + str(i),
                                    text="病历" + str(i), primary_diagnosis="病", diagnoses=["病"],
                                    labels=[name]) for i, name in enumerate(["甲", "乙"])]
                (prepared / f"{split}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in data[split]), encoding="utf-8")
            (prepared / "patient_split.csv").write_text("patient_id,split\n", encoding="utf-8")
            inputs = {p.name: file_hash(p) for p in prepared.iterdir()}
            blind_hash = digest([(r["patient_id"], r["visit_id"], r["text"]) for r in data["validation"]])
            run = root / "work/runs/demo"
            out = run / "validation"
            result = [dict(predicted_names=[n], status="ok", finish_reason="eos", generated_tokens=2)
                      for n in ["甲", "乙"]]

            def fake_fit(base, folder, catalogue, train, validation, settings, seed):
                self.assertEqual([v.visit_id for v in train], ["train0", "train1"])
                best = dict(epoch=1, validation={"predictions_sha256": digest(result)})
                write_json(folder / "best.json", best)
                write_json(folder / "training.json", {"best": best})
                write_json(folder / "tokenizer/tokenizer.json", {"test": True})
                checkpoint = folder / "checkpoints/epoch-1"
                write_json(checkpoint / "adapter_config.json", {"test": True})
                (checkpoint / "adapter_model.safetensors").write_bytes(b"unit test stub")

            def cli(command, *args):
                argv = ["research", command, "--config", str(config), "--run-id", "demo", *args]
                with patch.object(sys, "argv", argv), patch("builtins.print"):
                    main()

            with (patch.dict(runs.PREPARED_HASHES, inputs),
                  patch.dict(runs.SOURCE_HASHES, {runs.CATALOGUE: file_hash(catalogue_file)}),
                  patch.dict(runs.BLIND_VIEW_HASHES, {"validation": blind_hash}),
                  patch.object(runs, "save_environment"), patch.object(runs, "software", return_value={}),
                  patch.object(runs, "local_model", return_value=(root, {"test": True})),
                  patch.object(runs, "fit", side_effect=fake_fit), patch.object(runs, "load_bundle"),
                  patch.dict(sys.modules, {"torch": object()})):
                cli("train-mixed", "--representation", "names", "--seed", "17", "--smoke")
                with self.assertRaisesRegex(ValueError, "Smoke evaluates validation"):
                    cli("predict", "--split", "test")
                with patch.object(runs, "predict_texts", side_effect=[[result[0]], InterruptedError]):
                    with self.assertRaises(InterruptedError):
                        cli("predict", "--split", "validation")
                self.assertFalse((out / "prediction_manifest.json").exists())
                with patch.object(runs, "predict_texts", return_value=[result[1]]) as backend:
                    cli("predict", "--split", "validation")
                    self.assertEqual(backend.call_count, 1)
                    self.assertEqual(backend.call_args.args[1], ["病历1"])
                with patch.object(runs, "load_bundle", side_effect=AssertionError("unexpected model load")):
                    cli("predict", "--split", "validation")
                    cli("score", "--split", "validation")
                    cli("score", "--split", "validation")
                metrics = read_json(out / "metrics.json")
                self.assertEqual((metrics["run_kind"], metrics["n_visits"], metrics["jaccard"]), ("smoke", 2, 1))
                published = (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(line)["visit_id"] for line in published], ["validation0", "validation1"])
                self.assertTrue(read_json(out / "prediction_manifest.json")["reload_matches_validation"])
                with (out / "predictions.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(published[0] + "\n")
                with self.assertRaisesRegex(ValueError, "Unexpected contents"):
                    cli("score", "--split", "validation")

    @staticmethod
    def prediction(patient_id, visit_id, names, **updates):
        return {
            "schema_version": 1, "run_id": "demo", "source_namespace": "labelled", "split": "test",
            "patient_id": patient_id, "visit_id": visit_id, "arm": "mixed_names", "model_seed": 17,
            "predicted_names": names, "status": "ok", "finish_reason": "eos", "generated_tokens": 5,
            **updates,
        }

    @staticmethod
    def score(visits, rows):
        return score_rows(visits, rows, ["甲", "乙", "丙", "丁"],
                          split="test", run_id="demo", arm="mixed_names", seed=17)
