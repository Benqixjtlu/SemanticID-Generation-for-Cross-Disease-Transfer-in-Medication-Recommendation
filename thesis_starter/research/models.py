"""Fetch only the pinned public Qwen snapshot. No clinical inputs in this module."""

import json
from hashlib import sha1
import os
import subprocess

from .artifacts import file_hash, single_writer, write_json


REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
FILES = ("config.json", "generation_config.json", "LICENSE", "merges.txt",
         "tokenizer.json", "tokenizer_config.json", "vocab.json", "model.safetensors")


def prepare_model(lock_path):
    root = lock_path.parent
    with single_writer(root):
        folder = root / "qwen" / REVISION
        folder.mkdir(parents=True, exist_ok=True)
        entries = json.loads(lock_path.read_text("utf-8")) if lock_path.exists() else {}
        if "qwen" in entries and (entries["qwen"]["repo"], entries["qwen"]["revision"]) != (REPO, REVISION):
            raise ValueError("Existing lock refers to another Qwen version")
        tree_url = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}"
        curl = ["curl.exe" if os.name == "nt" else "curl",
                "--fail", "--silent", "--show-error", "--location", "--retry", "3"]
        tree = {f["path"]: f for f in json.loads(subprocess.check_output(curl + [tree_url]))}
        locked = {}
        for name in FILES:
            meta = tree[name]
            path = folder / name
            part = folder / (name + ".part")
            if not path.exists():
                if not part.exists() or part.stat().st_size != meta["size"]:
                    subprocess.run(curl + ["--continue-at", "-", "--output", str(part),
                                   f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"], check=True)
                source = part
            else:
                source = path
            checksum = file_hash(source)
            if "lfs" in meta:
                valid = checksum == meta["lfs"]["oid"]
            else:
                content = source.read_bytes()
                valid = sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest() == meta["oid"]
            if not valid or source.stat().st_size != meta["size"]:
                raise ValueError(f"Official checksum mismatch: {name}")
            if source == part:
                part.replace(path)
            locked[name] = {"bytes": meta["size"], "sha256": checksum}
        entries["qwen"] = {"repo": REPO, "revision": REVISION, "files": locked}
        write_json(lock_path, entries)
        return lock_path


def local_model(lock_path):
    info = json.loads(lock_path.read_text("utf-8"))["qwen"]
    if (info["repo"], info["revision"]) != (REPO, REVISION) or set(info["files"]) != set(FILES):
        raise ValueError("Incomplete or incompatible official Qwen lock")
    folder = lock_path.parent / "qwen" / REVISION
    for name, spec in info["files"].items():
        path = folder / name
        if path.stat().st_size != spec["bytes"] or file_hash(path) != spec["sha256"]:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    return folder, info


def check_model(config):
    """Verify the locked Qwen and exercise LoRA on one invented admission."""
    from dataclasses import replace

    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    from ..cdrugred_records import load_catalogue
    from .artifacts import now
    from .names import PROMPT_INSTRUCTION, PROTOCOL_VERSION, make_example
    from .training import Bundle, _base, _codec, _probe

    folder, info = local_model(config.model_lock)
    catalogue = load_catalogue(config.catalogue_file)
    # This short operator check has its own explicit decoding limits.
    settings = replace(config.sft, max_drugs=1, answer_tokens=min(config.sft.answer_tokens, 64))
    codec = _codec(folder, catalogue, settings)
    tok = codec.tokenizer
    for name in catalogue:
        ids = codec.encode_set([name])
        if (codec.decode_set(ids) != [name] or tok.decode(ids[:-1], clean_up_tokenization_spaces=False) != name
                or any(target not in codec.allowed(ids[:i]) for i, target in enumerate(ids))):
            raise ValueError("Catalogue spelling or generation constraints failed to round-trip")
    text = "出院诊断：合成诊断\n现病史：合成病史，仅作算子验证。"
    messages = [{"role": "system", "content": PROMPT_INSTRUCTION}, {"role": "user", "content": text}]
    closed = tok.apply_chat_template([*messages, {"role": "assistant", "content": catalogue[0]}],
                                     tokenize=True, add_generation_prompt=False)
    if closed[-2:] != [codec.eos_id, codec.separator]:
        raise ValueError("Tokenizer EOS does not match the assistant's chat-template terminator")
    seed = 17
    set_seed(seed)
    base = _base(folder, settings)
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=settings.lora_r, lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    ))
    example = make_example(codec, text, [catalogue[0]], settings.context_tokens, settings.answer_tokens)
    probe = _probe(Bundle(model, codec, settings), example, text)
    if probe["finish_reason"] != "eos":
        raise RuntimeError("The one-drug constrained probe did not reach EOS")
    trainable, total = model.get_nb_trainable_parameters()
    report = dict(checked_at_utc=now(), repo=info["repo"], revision=info["revision"],
                  locked_files=len(info["files"]), local_files_only=True,
                  device=str(model.device), dtype=str(base.dtype), seed=seed,
                  tokenizer=type(tok).__name__, special_token_ids=tok.all_special_ids,
                  eos_id=codec.eos_id, pad_id=tok.pad_token_id, separator_id=codec.separator,
                  catalogue_names_checked=len(catalogue), protocol=PROTOCOL_VERSION,
                  total_parameters=total, trainable_parameters=trainable, attention="sdpa",
                  probe_input="synthetic", max_drugs=settings.max_drugs,
                  answer_tokens=settings.answer_tokens, forward_backward_generation=probe)
    write_json(config.work_root / "reports" / "models-check.json", report)
    return report
