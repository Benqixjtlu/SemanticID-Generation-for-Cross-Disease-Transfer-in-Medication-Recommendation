"""Typed views of prepared admissions and an ID-aligned prediction scorer."""

from dataclasses import dataclass
import json

from ..data import Visit
from ..evaluation import evaluate


@dataclass(frozen=True)
class Case:
    patient_id: str
    visit_id: str
    text: str


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def load_split(directory, split, *, blind=False):
    if split not in ("train", "validation", "test"):
        raise ValueError("Unsupported labelled split")
    visits = []
    seen = set()
    for row in read_rows(directory / (split + ".jsonl")):
        patient, stay, text = row["patient_id"], row["visit_id"], row["text"]
        if not all(isinstance(x, str) and x.strip() for x in (patient, stay, text)) or stay in seen:
            raise ValueError("Invalid or duplicate admission key")
        seen.add(stay)
        if blind:
            visits.append(Case(patient, stay, text))
            continue
        labels = row["labels"]
        if labels is not None and (not isinstance(labels, list)
                                   or any(not isinstance(name, str) or not name.strip() for name in labels)
                                   or len(labels) != len(set(labels))):
            raise ValueError("Invalid discharge label field")
        primary = row["primary_diagnosis"]
        diagnoses = row["diagnoses"]
        if (not isinstance(primary, str) or not isinstance(diagnoses, list)
                or any(not isinstance(dx, str) or not dx.strip() for dx in diagnoses)
                or (primary and diagnoses[:1] != [primary])):
            raise ValueError("Invalid prepared diagnosis fields")
        secondary = diagnoses[1:] if primary else diagnoses
        visits.append(Visit(patient, stay, primary, text, None if labels is None else frozenset(labels),
                            tuple(secondary)))
    return visits


def validate_prediction(row, case, ranks, *, split, run_id, arm, seed):
    expected = dict(schema_version=1, run_id=run_id, source_namespace="labelled",
                    split=split, arm=arm, model_seed=seed, patient_id=case.patient_id,
                    visit_id=case.visit_id)
    if (type(row.get("schema_version")) is not int or type(row.get("model_seed")) is not int
            or any(row.get(k) != v for k, v in expected.items())):
        raise ValueError("Prediction metadata does not match the requested admissions and run")
    names = row.get("predicted_names")
    if (not isinstance(names, list) or any(not isinstance(n, str) or n not in ranks for n in names)
            or names != sorted(set(names), key=ranks.__getitem__)):
        raise ValueError("Invalid or noncanonical predicted drug list")
    finish = row.get("status"), row.get("finish_reason")
    if arm in ("frequency", "tfidf_logistic"):
        if finish != ("ok", "classifier") or "generated_tokens" not in row or row["generated_tokens"] is not None:
            raise ValueError("Invalid classifier result")
    elif (finish not in (("ok", "eos"), ("truncated", "length"))
          or type(row.get("generated_tokens")) is not int or row["generated_tokens"] < 1):
        raise ValueError("Unfinished or invalid generation")


def score_rows(visits, rows, catalogue, *, split, run_id, arm, seed):
    cases = {v.visit_id: v for v in visits}
    if len(cases) != len(visits):
        raise ValueError(f"Duplicate gold visit IDs: {len(visits) - len(cases)}")
    ranks = {name: i for i, name in enumerate(catalogue)}
    if any(v.discharge_medications is not None and v.discharge_medications.difference(ranks)
           for v in visits):
        raise ValueError("Gold contains a drug outside the catalogue")
    rows_by_id = {}
    duplicates = 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("visit_id"), str):
            raise ValueError("Invalid prediction visit ID")
        key = row["visit_id"]
        duplicates += int(key in rows_by_id)
        rows_by_id[key] = row
    missing = len(cases.keys() - rows_by_id.keys())
    extra = len(rows_by_id.keys() - cases.keys())
    if missing or extra or duplicates:
        raise ValueError(f"Prediction ID mismatch: missing={missing}, extra={extra}, duplicates={duplicates}")
    predictions = {}
    empty = truncated = 0
    for key, row in rows_by_id.items():
        validate_prediction(row, cases[key], ranks, split=split, run_id=run_id, arm=arm, seed=seed)
        predictions[key] = row["predicted_names"]
        if cases[key].discharge_medications is not None:
            empty += int(not predictions[key])
            truncated += int(row["status"] == "truncated")
    scores = evaluate(visits, predictions)
    return dict(n_patients=scores.n_patients, n_visits=scores.n_visits,
                n_missing_gold=scores.n_missing_gold, n_both_empty=scores.n_both_empty,
                empty_predictions=empty, prediction_coverage=1.0, truncated=truncated, invalid=0,
                jaccard=scores.averages.jaccard, f1=scores.averages.f1,
                overall=scores.averages.overall)
