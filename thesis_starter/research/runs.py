"""Train, publish blind predictions, and rescore the fixed mixed-cohort experiment."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

from ..cdrugred_records import load_catalogue
from ..prepare_cdrugred import CATALOGUE, SOURCE_HASHES
from .artifacts import digest, file_hash, now, read_json, single_writer, write_json
from .audit import BLIND_VIEW_HASHES, FIXED_PREPARE_ID, PREPARED_HASHES
from .environment import save_environment, software
from .models import local_model
from .records import load_split, read_rows, score_rows, validate_prediction
from .training import SFTSettings, fit, load_bundle, predict_texts


def run_folder(config, run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("Invalid run ID")
    return config.work_root / "runs" / run_id


def checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Unexpected contents of {path.name}")
    return expected


def protocol_files():
    folder = Path(__file__).parent
    return {name: file_hash(folder / name) for name in ("training.py", "names.py")}


def bundle_files(run):
    best = read_json(run / "best.json")
    parent = run / "checkpoints" / f"epoch-{int(best['epoch'])}"
    files = [parent / "adapter_config.json", parent / "adapter_model.safetensors", run / "best.json",
             *(p for p in (run / "tokenizer").iterdir() if p.is_file())]
    return {p.relative_to(run).as_posix(): file_hash(p) for p in files}


def counts(visits):
    return {"visits": len(visits), "patients": len({v.patient_id for v in visits})}


def train(config, run_id, seed, smoke):
    if config.prepare_dir.name != FIXED_PREPARE_ID:
        raise ValueError("Names baseline requires the fixed preparation")
    run = run_folder(config, run_id)
    with single_writer(run):
        base, model = local_model(config.model_lock)
        hashes = {name: checked(config.prepare_dir / name, PREPARED_HASHES[name])
                  for name in ("train.jsonl", "validation.jsonl", "patient_split.csv")}
        hashes[CATALOGUE] = checked(config.catalogue_file, SOURCE_HASHES[CATALOGUE])
        catalogue = load_catalogue(config.catalogue_file)
        train_set, validation = (load_split(config.prepare_dir, s) for s in ("train", "validation"))
        settings = config.sft
        if smoke:
            train_set, validation = train_set[:24], validation[:8]
            settings = replace(settings, max_epochs_mixed=1)
        protocol = {"config": config.resolved(), "settings": asdict(settings), "run_id": run_id,
                    "run_kind": "smoke" if smoke else "formal", "model_seed": seed,
                    "arm": "mixed_names", "representation": "names", "prepare_id": FIXED_PREPARE_ID,
                    "inputs": hashes, "model": model, "packages": software(), "code": protocol_files(),
                    "train": counts(train_set), "validation": counts(validation),
                    "sampling": "first 24 train / 8 validation in fixed file order" if smoke else "all",
                    "train_ids_sha256": digest([(v.patient_id, v.visit_id) for v in train_set]),
                    "validation_ids_sha256": digest([(v.patient_id, v.visit_id) for v in validation])}
        manifest_path = run / "manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest["protocol_sha256"] != digest(protocol):
                raise ValueError("Run ID already binds a different protocol")
            if manifest["status"] == "trained":
                if bundle_files(run) != manifest["bundle_sha256"]:
                    raise ValueError("Saved bundle checksum mismatch")
                checked(run / "training.json", manifest["training_sha256"])
                return manifest_path
        else:
            if any(p.name != ".lock" for p in run.iterdir()):
                raise FileExistsError("Run directory contains unrelated files")
            def git(*args):
                result = subprocess.run(["git", *args], cwd=config.project_root,
                                        capture_output=True, text=True, encoding="utf8", errors="replace")
                return result.stdout.strip() if result.returncode == 0 else None
            manifest = dict(schema_version=1, stage="train-mixed", status="training", parent_id=None,
                            started_utc=now(), protocol=protocol, protocol_sha256=digest(protocol),
                            result_type="measured", git_head=git("rev-parse", "HEAD"),
                            working_tree=git("status", "--short"))
            write_json(manifest_path, manifest)
        save_environment(run / "env")
        # A crash after the trainer published training.json only needs manifest publication.
        log = run / "training.json"
        if not log.exists():
            fit(base, run, catalogue, train_set, validation, settings, seed)
        manifest.update(status="trained", finished_utc=now(), bundle_sha256=bundle_files(run),
                        training_sha256=file_hash(log))
        write_json(manifest_path, manifest)
        return manifest_path


def evaluation_view(config, run, split, *, blind):
    manifest = read_json(run / "manifest.json")
    p = manifest["protocol"]
    if (manifest["status"] != "trained" or manifest["protocol_sha256"] != digest(p)
            or p["run_id"] != run.name or p["prepare_id"] != config.prepare_dir.name):
        raise ValueError("Run manifest is incomplete or incompatible")
    if p["run_kind"] not in ("smoke", "formal"):
        raise ValueError("Unknown training run kind")
    smoke = p["run_kind"] == "smoke"
    if split != ("validation" if smoke else "test"):
        raise ValueError("Smoke evaluates validation. Formal evaluates the fixed test split.")
    checked(config.catalogue_file, p["inputs"][CATALOGUE])
    if not blind:
        checked(config.prepare_dir / (split + ".jsonl"), PREPARED_HASHES[split + ".jsonl"])
    cases = load_split(config.prepare_dir, split, blind=blind)
    if blind and digest([(v.patient_id, v.visit_id, v.text) for v in cases]) != BLIND_VIEW_HASHES[split]:
        raise ValueError("Admission inputs differ from the frozen blind view")
    if smoke:
        cases = cases[:p["validation"]["visits"]]
        if digest([(v.patient_id, v.visit_id) for v in cases]) != p["validation_ids_sha256"]:
            raise ValueError("Validation sample membership changed")
    elif counts(cases) != {"visits": 730, "patients": 382}:
        raise ValueError("Formal test population differs from the fixed split")
    return manifest, p, cases, load_catalogue(config.catalogue_file)


def predict(config, run_id, split):
    import torch

    run = run_folder(config, run_id)
    with single_writer(run):
        m, p, cases, catalogue = evaluation_view(config, run, split, blind=True)
        base, model = local_model(config.model_lock)
        if (model != p["model"] or bundle_files(run) != m["bundle_sha256"] or
                protocol_files() != p["code"] or software() != p["packages"]):
            raise ValueError("Inference bundle, environment or generation code changed")
        out = run / split
        out.mkdir(exist_ok=True)
        path = out / "predictions.jsonl"
        meta = out / "prediction_manifest.json"
        input_hash = digest([(c.patient_id, c.visit_id, c.text) for c in cases])
        signature = digest([m["protocol_sha256"], m["bundle_sha256"], input_hash, split])
        if meta.exists():
            saved = read_json(meta)
            if saved["signature"] != signature or file_hash(path) != saved["predictions_sha256"]:
                raise ValueError("Published predictions differ from the bound run")
            return path
        cache = out / ".incomplete"
        cache.mkdir(exist_ok=True)
        binding = cache / "signature.json"
        if binding.exists() and read_json(binding) != signature:
            raise ValueError("Existing partial predictions bind different inputs")
        write_json(binding, signature)
        settings = SFTSettings(**p["settings"])
        bundle = load_bundle(base, run, catalogue, settings)
        if settings.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows, outputs = [], []
        ranks = {n: i for i, n in enumerate(catalogue)}
        key = dict(split=split, run_id=run_id, arm=p["arm"], seed=p["model_seed"])
        seconds = 0.
        for start in range(0, len(cases), settings.predict_batch):
            batch = cases[start:start + settings.predict_batch]
            chunk = cache / f"{start}.json"
            if not chunk.exists():
                began = perf_counter()
                generated = predict_texts(bundle, [c.text for c in batch])
                write_json(chunk, {"outputs": generated, "seconds": perf_counter() - began})
            result = read_json(chunk)
            seconds += result["seconds"]
            for c, r in zip(batch, result["outputs"], strict=True):
                row = dict(schema_version=1, run_id=run_id, source_namespace="labelled", split=split,
                           patient_id=c.patient_id, visit_id=c.visit_id, arm=p["arm"],
                           model_seed=p["model_seed"], **r)
                validate_prediction(row, c, ranks, **key)
                rows.append(row)
                outputs.append(r)
        if p["run_kind"] == "smoke" and digest(outputs) != read_json(run / "best.json")["validation"]["predictions_sha256"]:
            raise RuntimeError("Reloaded predictions differ from validation before saving")
        tmp = out / "predictions.jsonl.tmp"
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(path)
        write_json(meta, dict(signature=signature, predictions_sha256=file_hash(path),
                              protocol_sha256=m["protocol_sha256"], input_view_sha256=input_hash,
                              run_id=run_id, split=split, published_utc=now(), **counts(cases),
                              reload_matches_validation=True if p["run_kind"] == "smoke" else None,
                              generation_seconds=seconds, visits_per_second=len(rows)/seconds,
                              mean_generated_tokens=sum(r["generated_tokens"] for r in rows)/len(rows),
                              peak_allocated_bytes=torch.cuda.max_memory_allocated() if settings.device=="cuda" else None,
                              peak_reserved_bytes=torch.cuda.max_memory_reserved() if settings.device=="cuda" else None))
        return path


def score(config, run_id, split):
    run = run_folder(config, run_id)
    with single_writer(run):
        out = run / split
        if not (out / "prediction_manifest.json").is_file():
            raise ValueError("Scoring requires a complete published prediction file")
        meta = read_json(out / "prediction_manifest.json")
        path = out / "predictions.jsonl"
        checked(path, meta["predictions_sha256"])
        m, p, visits, catalogue = evaluation_view(config, run, split, blind=False)
        view_hash = digest([(v.patient_id, v.visit_id, v.text) for v in visits])
        if meta["signature"] != digest([m["protocol_sha256"], m["bundle_sha256"], view_hash, split]):
            raise ValueError("Prediction inputs do not match the fixed scoring cohort")
        metrics = score_rows(visits, read_rows(path), catalogue, split=split, run_id=run_id,
                             arm=p["arm"], seed=p["model_seed"])
        metrics.update(run_id=run_id, split=split, result_type="measured", run_kind=p["run_kind"],
                       predictions_sha256=meta["predictions_sha256"], prepare_id=p["prepare_id"],
                       training=p["train"], model_seed=p["model_seed"])
        dest = out / "metrics.json"
        if dest.exists():
            if read_json(dest) != metrics:
                raise ValueError("Previously published metrics disagree with recomputation")
        else:
            write_json(dest, metrics)
        return dest
