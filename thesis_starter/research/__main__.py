"""Command line for the local mixed-cohort drug-name baseline."""

import argparse
import os
from pathlib import Path

from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="command")
    for command in ("doctor", "prepare-model", "models-check", "audit", "train-mixed", "predict", "score"):
        sub = subs.add_parser(command)
        sub.add_argument("--config", required=True, type=Path)
        if command in ("train-mixed", "predict", "score"):
            sub.add_argument("--run-id", required=True)
        if command == "train-mixed":
            sub.add_argument("--representation", choices=["names"], required=True)
            sub.add_argument("--seed", required=True, type=int)
            sub.add_argument("--smoke", action="store_true", help="24 train / 8 validation, one epoch")
        if command in ("predict", "score"):
            sub.add_argument("--split", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "prepare-model":
        from .models import prepare_model
        print(prepare_model(config.model_lock))
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if args.command == "doctor":
        from .environment import doctor
        doctor(config)
        print(config.work_root / "reports" / "doctor.json")
    elif args.command == "models-check":
        from .models import check_model
        check_model(config)
        print(config.work_root / "reports" / "models-check.json")
    elif args.command == "audit":
        from .audit import audit
        print(audit(config.prepare_dir, config.catalogue_file, config.work_root))
    elif args.command == "train-mixed":
        from .runs import train
        print(train(config, args.run_id, args.seed, args.smoke))
    elif args.command == "predict":
        from .runs import predict
        print(predict(config, args.run_id, args.split))
    elif args.command == "score":
        from .runs import score
        print(score(config, args.run_id, args.split))


if __name__ == "__main__":
    main()
