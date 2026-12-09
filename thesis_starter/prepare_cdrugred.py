"""Prepare the labelled CDrugRed split and evaluate the two mixed-cohort baselines."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from random import Random
from uuid import uuid4

from .cdrugred_baselines import benchmark
from .cdrugred_records import load_catalogue, load_visits


TRAIN = "CDrugRed_train.jsonl"
PHASE_A = "CDrugRed_test-A.jsonl"
CATALOGUE = "候选药物列表.json"
SOURCE = "https://github.com/bxx-seu/CDrugRed/tree/a41b23b85aeb65be69d545959a143fc971237dd1"
SOURCE_HASHES = {
    TRAIN: "391d9a875966763172f4410f485d24bb904b6e25d3e4dbc99752a8aa90bbe4c7",
    PHASE_A: "5e2ea2824f1bc92a3d363ce0631d427b580325484d69ce8ab010286c49916f45",
    CATALOGUE: "1faab0242c9a9a256d463695e603e85728839c3fa2c892870fc7116ba2c40c34",
}


def split_patients(rows, seed):
    """Shuffle a stable list of unique patients. Keep every visit of a person together."""
    patients = sorted({row["patient_id"] for row in rows})
    if len(patients) < 3:
        raise ValueError("At least three labelled patients are needed for three disjoint sets.")
    Random(seed).shuffle(patients)
    n_train = min(len(patients) - 2, max(1, len(patients) * 7 // 10))
    n_validation = max(1, len(patients) // 10)
    sets = {
        "train": patients[:n_train],
        "validation": patients[n_train:n_train + n_validation],
        "test": patients[n_train + n_validation:],
    }
    assignment = {person: name for name, people in sets.items() for person in people}
    splits = {name: [] for name in sets}
    for row in rows:
        splits[assignment[row["patient_id"]]].append(row)
    return splits, assignment


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def split_tables(folder, splits, catalogue):
    """Count exact primary-diagnosis names; comorbid diagnoses do not define groups."""
    n_meds = {}
    stats = {}
    cohorts = []
    for name, rows in splits.items():
        frequencies = Counter(drug for row in rows for drug in row["labels"])
        n_meds[name] = frequencies
        patients_by_dx = defaultdict(set)
        drugs_by_dx = defaultdict(set)
        visits_by_dx = Counter()
        for row in rows:
            dx = row["primary_diagnosis"]
            patients_by_dx[dx].add(row["patient_id"])
            drugs_by_dx[dx].update(row["labels"])
            visits_by_dx[dx] += 1
        for dx, count in visits_by_dx.most_common():
            cohorts.append((name, dx, len(patients_by_dx[dx]), count, len(drugs_by_dx[dx])))
        stats[name] = {
            "patients": len({row["patient_id"] for row in rows}),
            "visits": len(rows),
            "drug_types": len(frequencies),
            "drug_events": frequencies.total(),
            "primary_diagnosis_names": len(visits_by_dx),
        }
    for name, counts in n_meds.items():
        unseen = counts.keys() - n_meds["train"].keys()
        stats[name]["drug_types_unseen_in_train"] = len(unseen)
        stats[name]["drug_events_unseen_in_train"] = sum(counts[drug] for drug in unseen)
    write_csv(folder / "primary_diagnosis_counts.csv",
              ["split", "primary_diagnosis", "patients", "visits", "distinct_drugs"], cohorts)
    write_csv(folder / "medication_counts.csv", ["drug", *splits],
              ([drug, *(n_meds[name][drug] for name in splits)] for drug in catalogue))
    return stats


def shared_values(left, right, field):
    """Values only; raw IDs from different source files may use separate namespaces."""
    return len({r[field] for r in left} & {r[field] for r in right})


def prepare(raw_dir, output_root, seed):
    inputs = {}
    for filename in (TRAIN, PHASE_A, CATALOGUE):
        path = raw_dir / filename
        inputs[filename] = {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}
    pinned = all(inputs[name]["sha256"] == digest for name, digest in SOURCE_HASHES.items())
    catalogue = load_catalogue(raw_dir / CATALOGUE)
    labelled, train_audit = load_visits(raw_dir / TRAIN, catalogue, labelled=True)
    phase_a, phase_a_audit = load_visits(raw_dir / PHASE_A, catalogue, labelled=False)
    splits, assignment = split_patients(labelled, seed)
    overlaps = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        counts = {key: shared_values(splits[left], splits[right], key)
                  for key in ("patient_id", "visit_id", "text")}
        if counts["patient_id"] or counts["visit_id"]:
            raise ValueError("Patient or visit leakage across internal partitions.")
        overlaps[f"{left}/{right}"] = counts

    output_root.mkdir(parents=True, exist_ok=True)
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    destination = output_root / run
    # Publish a complete run in one rename. A failed rerun leaves the previous run intact.
    folder = output_root / f".prepare-{run}"
    folder.mkdir()
    try:
        write_csv(folder / "patient_split.csv", ["patient_id", "split"], sorted(assignment.items()))
        for name, rows in splits.items():
            write_jsonl(folder / f"{name}.jsonl", rows)
        write_jsonl(folder / "phase_a_unlabelled.jsonl", phase_a)
        stats = split_tables(folder, splits, catalogue)
        print("Patient split verified. Fitting frequency and TF-IDF baselines...", flush=True)
        baselines, predictions = benchmark(splits, catalogue)
        write_jsonl(folder / "test_predictions.jsonl", predictions)
        summary = {
            "inputs": inputs, "matching_public_revision": SOURCE if pinned else None,
            "seed": seed, "catalogue_size": len(catalogue),
            "runtime": {"python": platform.python_version(),
                        **{dep: version(dep) for dep in ("numpy", "scipy", "scikit-learn")}},
            "input_audits": {"labelled": train_audit, "phase_a": phase_a_audit},
            "splits": stats, "internal_shared_values": overlaps,
            "trainfile_phase_a_shared_values": {
                key: shared_values(labelled, phase_a, key) for key in ("patient_id", "visit_id", "text")
            },
            "baselines": baselines,
        }
        (folder / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        folder.rename(destination)
    except BaseException:
        # This run creates only regular output files directly under its unique staging folder.
        if folder.is_dir():
            for partial in folder.iterdir():
                partial.unlink()
            folder.rmdir()
        raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/cdrugred/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("data/cdrugred/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.raw_dir, args.output_root, args.seed)
    print(f"Completed run: {result}")


if __name__ == "__main__":
    main()
