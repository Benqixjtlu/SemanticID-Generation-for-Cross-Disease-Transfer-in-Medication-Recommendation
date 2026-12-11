"""Read-only verification of the frozen CDrugRed preparation and its two baselines."""

import csv
from collections import Counter
from itertools import combinations
import json
from math import isclose
from pathlib import Path

from ..cdrugred_records import load_catalogue, load_visits
from ..data import Visit
from ..prepare_cdrugred import CATALOGUE, PHASE_A, SOURCE_HASHES, TRAIN, shared_values
from .artifacts import file_hash, single_writer, write_json
from .records import read_rows, score_rows


FIXED_PREPARE_ID = "20261208T074433Z-e89326f2"
# Inference can verify the same admissions without hashing discharge labels.
BLIND_VIEW_HASHES = {
    "validation": "491c9fb00350ef153f9930d233d22c70dc19ef3a2c9877f3eb50592f61c6eb66",
    "test": "fed09253387df744fc3f0bc365b1c65adda237a7b380811cd98b9c26b422b58e",
}
# Captured from the original local run. These pin the patient list, ordering,
# predictions and summaries independently of later changes to the preparation code.
PREPARED_HASHES = {
    "medication_counts.csv": "697b7e065b340e8454c9975c13df815b61e56b6b942437a8a3cfe692b1b23091",
    "patient_split.csv": "3b650393ef8f6524d4480847c54a67419f0d40b758420cc325e74b67cd8d521e",
    "phase_a_unlabelled.jsonl": "5594be4d73ce1a3acd8772f2ab159335672ee715a1d468801830490daf157cb2",
    "primary_diagnosis_counts.csv": "8aeba18cd2e9a0a44af542099f068d68eb43ccb4891a540537cab39a7788dcf5",
    "summary.json": "da74a5029a90e8f01228e21ce3eee4cca0fce02c055829ef36e930f387145dd3",
    "test.jsonl": "65c157204076e6fd03f84db0a305de4bed087a1b6f992b10b022d370ab8e444c",
    "test_predictions.jsonl": "ba0b562d088aa598f3d47c9de39394268eac28ff3055fab487c77b551e6e16f8",
    "train.jsonl": "fa25fe241e93f21c1090b0a493f81fb8c5bc68313df51c638f653836966922d1",
    "validation.jsonl": "6a002eb71dce3c2677e0818628ef05a62d72acaeabdd5bdd72bbaee6a7edc36b",
}
BASELINES = ("frequency", "tfidf_logistic")


def _fingerprint(path, expected):
    digest = file_hash(path)
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return {"sha256": digest, "bytes": path.stat().st_size}


def _indexed(rows, field):
    by_id = {row[field]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate {field}: {len(rows) - len(by_id)} repeated rows")
    return by_id


def _check_splits(splits, labelled, patient_list):
    """Require complete raw-to-prepared equality and the saved patient assignment."""
    patients = _indexed(patient_list, "patient_id")
    all_rows = [row for rows in splits.values() for row in rows]
    if _indexed(all_rows, "visit_id") != _indexed(labelled, "visit_id"):
        raise ValueError("Prepared visit fields or membership differ from the labelled source")
    if set(patients) != {row["patient_id"] for row in all_rows}:
        raise ValueError("Patient list coverage differs from the prepared visits")
    for split, rows in splits.items():
        if any(patients[row["patient_id"]]["split"] != split for row in rows):
            raise ValueError(f"Patient assignment differs from {split} visits")
    overlaps = {}
    for left, right in combinations(splits, 2):
        counts = {key: shared_values(splits[left], splits[right], key)
                  for key in ("patient_id", "visit_id", "text")}
        if any(counts.values()):
            raise ValueError(f"Unexpected overlap across {left}/{right}: {counts}")
        overlaps[f"{left}/{right}"] = counts
    return overlaps


def _legacy_predictions(gold_by_id, predictions, arm, catalogue):
    by_id = _indexed(predictions, "visit_id")
    missing = gold_by_id.keys() - by_id.keys()
    extra = by_id.keys() - gold_by_id.keys()
    if missing or extra:
        raise ValueError(f"Prediction coverage mismatch: missing={len(missing)}, extra={len(extra)}")
    rank = {name: index for index, name in enumerate(catalogue)}
    for visit_id, prediction in by_id.items():
        names = prediction[arm]
        if (not isinstance(names, list) or any(type(name) is not str or name not in rank for name in names)
                or len(names) != len(set(names))):
            raise ValueError(f"Invalid medication array in {arm} predictions")
        yield {
            "schema_version": 1, "source_namespace": "labelled", "split": "test",
            "run_id": FIXED_PREPARE_ID, "arm": arm, "model_seed": 42,
            "patient_id": gold_by_id[visit_id]["patient_id"], "visit_id": visit_id,
            "predicted_names": sorted(names, key=rank.__getitem__), "status": "ok",
            "finish_reason": "classifier", "generated_tokens": None,
        }


def audit(prepare_dir: Path, catalogue_file: Path, work_root: Path) -> Path:
    if prepare_dir.name != FIXED_PREPARE_ID:
        raise ValueError(f"Audit requires the fixed preparation {FIXED_PREPARE_ID}")
    files = {name: _fingerprint(prepare_dir / name, digest) for name, digest in PREPARED_HASHES.items()}
    raw_dir = catalogue_file.parent
    inputs = {name: _fingerprint(catalogue_file if name == CATALOGUE else raw_dir / name, digest)
              for name, digest in SOURCE_HASHES.items()}
    summary = json.loads((prepare_dir / "summary.json").read_text(encoding="utf-8-sig"))
    if inputs != summary["inputs"] or summary["seed"] != 42:
        raise ValueError("Raw inputs or seed disagree with the preparation summary")
    catalogue = load_catalogue(catalogue_file)
    labelled, labelled_audit = load_visits(raw_dir / TRAIN, catalogue, labelled=True)
    phase_a, phase_a_audit = load_visits(raw_dir / PHASE_A, catalogue, labelled=False)
    if (len(catalogue) != 651 or summary["input_audits"] != {"labelled": labelled_audit, "phase_a": phase_a_audit}
            or phase_a != list(read_rows(prepare_dir / "phase_a_unlabelled.jsonl"))):
        raise ValueError("Catalogue, raw audits or unlabelled Phase A preparation mismatch")
    splits = {split: list(read_rows(prepare_dir / f"{split}.jsonl"))
              for split in ("train", "validation", "test")}
    with (prepare_dir / "patient_split.csv").open(encoding="utf-8-sig", newline="") as source:
        overlaps = _check_splits(splits, labelled, list(csv.DictReader(source)))
    counts = {split: Counter(drug for row in rows for drug in row["labels"]) for split, rows in splits.items()}
    for split, rows in splits.items():
        unseen = counts[split].keys() - counts["train"].keys()
        stats = {
            "patients": len({row["patient_id"] for row in rows}), "visits": len(rows),
            "drug_types": len(counts[split]), "drug_events": counts[split].total(),
            "primary_diagnosis_names": len({row["primary_diagnosis"] for row in rows}),
            "drug_types_unseen_in_train": len(unseen),
            "drug_events_unseen_in_train": sum(counts[split][name] for name in unseen),
        }
        if stats != summary["splits"][split]:
            raise ValueError(f"Split counts differ for {split}")

    test = splits["test"]
    gold_by_id = _indexed(test, "visit_id")
    visits = [Visit(row["patient_id"], row["visit_id"], row["primary_diagnosis"], row["text"],
                    frozenset(row["labels"])) for row in test]
    predictions = list(read_rows(prepare_dir / "test_predictions.jsonl"))
    baselines = {}
    for arm in BASELINES:
        rows = list(_legacy_predictions(gold_by_id, predictions, arm, catalogue))
        metrics = score_rows(visits, rows, catalogue, split="test", run_id=FIXED_PREPARE_ID, arm=arm, seed=42)
        reference = summary["baselines"][arm]["test"]
        for key, old in (("jaccard", "mean_jaccard"), ("f1", "mean_f1"), ("overall", "chip_score")):
            if not isclose(metrics[key], reference[old], rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Recomputed {arm} {key} differs from preparation")
        baselines[arm] = metrics

    report = {
        "schema_version": 1, "prepare_id": FIXED_PREPARE_ID, "result_type": "measured",
        "source": summary["matching_public_revision"], "split_seed": 42,
        "raw_inputs": inputs, "prepared_files": files, "catalogue_size": len(catalogue),
        "splits": summary["splits"], "internal_shared_values": overlaps, "phase_a": phase_a_audit,
        "baselines": baselines,
    }
    folder = work_root / "reports" / f"audit-{FIXED_PREPARE_ID}"
    output = folder / "audit.json"
    with single_writer(folder):
        if output.is_file():
            if json.loads(output.read_text(encoding="utf-8")) != report:
                raise ValueError("Existing audit report differs from recomputation")
        else:
            write_json(output, report)
    return output
