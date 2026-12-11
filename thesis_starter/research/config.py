from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib

from .training import SFTSettings


@dataclass(frozen=True)
class Config:
    project_root: Path
    prepare_dir: Path
    catalogue_file: Path
    work_root: Path
    model_lock: Path
    sft: SFTSettings

    def resolved(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def load_config(path):
    with path.open("rb") as f:
        obj = tomllib.load(f)
    paths = ("prepare_dir", "catalogue_file", "work_root", "model_lock")
    if set(obj) != {*paths, "project_root", "sft", "schema_version"} or obj["schema_version"] != 1:
        raise ValueError("Expected a version 1 names configuration with explicit paths and [sft]")
    root = (path.resolve().parent / obj["project_root"]).resolve()
    resolved = {k: (root / obj[k]).resolve() for k in paths}
    return Config(root, **resolved, sft=SFTSettings(**obj["sft"]))
