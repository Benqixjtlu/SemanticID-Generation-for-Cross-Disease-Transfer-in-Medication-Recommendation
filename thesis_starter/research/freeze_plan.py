"""Freeze the mixed comparison and RQ2 cohort selection before the first Qwen test score."""

import argparse
import csv
from math import ceil
from pathlib import Path

from .artifacts import digest, file_hash, now, read_json, single_writer, write_json
from .audit import PREPARED_HASHES
from .config import load_config
from .runs import run_folder


CANDIDATES = ("2型糖尿病", "高血压", "脂肪肝")
SUPPORT_PATIENTS = 32
MIN_TEST_PATIENTS = 32


def target_rule(path):
    splits = ("train", "validation", "test")
    counts = {dx: {s: {"patients": 0, "visits": 0} for s in splits} for dx in CANDIDATES}
    # Only population counts from the fixed diagnosis table enter this decision.
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            dx, split = row["primary_diagnosis"], row["split"]
            if dx in counts and split in splits:
                counts[dx][split] = {k: int(row[k]) for k in ("patients", "visits")}
    selected = next((dx for dx in CANDIDATES
                     if counts[dx]["train"]["patients"] >= SUPPORT_PATIENTS
                     and counts[dx]["test"]["patients"] >= MIN_TEST_PATIENTS), None)
    return {
        "candidate_order": CANDIDATES, "primary_match": "exact prepared primary_diagnosis; no aliases",
        "counts_by_exact_primary": counts, "selected_target": selected,
        "target_support_patients": SUPPORT_PATIENTS, "minimum_independent_test_patients": MIN_TEST_PATIENTS,
        "feasibility": "first qualifying candidate; 32 test patients is a cohort-size floor, not a power calculation",
        "if_none_feasible": "report infeasible for these exact matches and budget",
        "support_selection": "sort eligible train patient IDs as strings, shuffle once with support seed, "
                             "take first 32; include each selected patient's target-primary admissions",
        "target_test": "all target-primary stays among independent internal test patients",
        "source_selection": "train and validation separately: drop patients ever having target primary, "
                            "then keep labelled admissions with nonempty non-target primary",
        "tuning": "source validation or fixed protocol only; no target validation labels",
        "seeds": {"support": 307, "rq": 101, "permutation": 211, "paired_training": [17, 29, 43],
                  "bootstrap": 401},
        "primary_metric": "mean visit Jaccard; paired patient bootstrap with 2000 replicates",
    }


def freeze_plan(config, run_id):
    run = run_folder(config, run_id)
    manifest = read_json(run / "manifest.json")
    p = manifest["protocol"]
    if (p["run_id"] != run_id or p["run_kind"] != "formal" or p["arm"] != "mixed_names"
            or digest(p) != manifest["protocol_sha256"] or p["config"] != config.resolved()):
        raise ValueError("Plan requires the same formal mixed-names configuration")
    pilot = run / "pilot.json"
    diagnosis_counts = config.prepare_dir / "primary_diagnosis_counts.csv"
    if file_hash(diagnosis_counts) != PREPARED_HASHES[diagnosis_counts.name]:
        raise ValueError("Frozen diagnosis counts changed")
    settings = p["settings"]
    epochs = settings["max_epochs_mixed"]
    steps = ceil(p["train"]["visits"] / (settings["micro_batch"] * settings["gradient_accumulation"]))
    plan = {
        "run_id": run_id, "prepare_id": p["prepare_id"], "training_protocol_sha256": manifest["protocol_sha256"],
        "code_sha256": p["code"], "pilot_sha256": file_hash(pilot), "train_pilot": read_json(pilot),
        "diagnosis_counts_sha256": PREPARED_HASHES[diagnosis_counts.name],
        "mixed_comparison": {
            "base_model_revision": p["model"]["revision"], "seed": p["model_seed"], "settings": settings,
            "roles": {"fit": p["train"], "select": p["validation"], "score": {"patients": 382, "visits": 730}},
            "input_hashes": p["inputs"], "prompt_tokens_max": settings["context_tokens"] - settings["answer_tokens"],
            "case_text": "same prepared diagnosis and history; preserve diagnosis then deterministic head/tail "
                         "of history as in the names protocol; reuse identical retained case content",
            "training": "independent LoRA starts from the same Qwen revision; same attention projections, "
                        "case order, optimizer and sample exposure; learned IDs also train their new token rows",
            "exposures": p["train"]["visits"] * epochs, "planned_optimizer_steps": steps * epochs,
            "select": "constrained greedy on all validation visits after each epoch; maximize mean of "
                      "visit-averaged Jaccard and F1; earliest epoch wins a tie",
            "decode": "ascending official catalogue rank, unique drugs, model-chosen EOS, retain only "
                      "closed drugs at cap; score all 730 rows including empty/truncated predictions",
            "max_drugs": settings["max_drugs"], "name_output_tokens_max": settings["answer_tokens"],
            "learned_output_tokens_max": 4 * settings["max_drugs"] + 1,
            "comparison_reporting": "report truncation and actual token lengths for each representation",
        },
        "rq2": target_rule(diagnosis_counts),
    }
    out = run / "plan.json"
    with single_writer(run / ".plan-lock"):
        if out.exists():
            saved = read_json(out)
            if saved["plan_sha256"] != digest(plan) or digest(saved["plan"]) != saved["plan_sha256"]:
                raise ValueError("Existing pre-score plan differs")
        else:
            if (run / "test" / "metrics.json").exists():
                raise ValueError("A first pre-score plan cannot be created after scoring")
            write_json(out, {"schema_version": 1, "created_utc": now(), "plan_sha256": digest(plan), "plan": plan})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(freeze_plan(load_config(args.config), args.run_id))
