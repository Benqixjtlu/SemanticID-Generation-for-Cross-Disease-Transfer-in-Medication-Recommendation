"""Local Qwen LoRA training on train/validation visits and label-free inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from random import Random
from time import perf_counter, sleep
from uuid import uuid4

from ..evaluation import evaluate
from .artifacts import digest, write_json
from .names import NameCodec, collate_training, generate_names, make_example, raw_prompt


@dataclass(frozen=True)
class SFTSettings:
    context_tokens: int = 2048
    answer_tokens: int = 256
    max_drugs: int = 64
    micro_batch: int = 1
    gradient_accumulation: int = 8
    learning_rate: float = 0.0002
    max_epochs_mixed: int = 3
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    decode: str = "greedy"
    device: str = "cuda"
    gradient_checkpointing: bool = True
    predict_batch: int = 1

    def __post_init__(self):
        for name in ("context_tokens", "answer_tokens", "max_drugs", "micro_batch",
                     "gradient_accumulation", "max_epochs_mixed", "lora_r",
                     "lora_alpha", "predict_batch"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.answer_tokens >= self.context_tokens:
            raise ValueError("context_tokens must leave room for the prompt")
        for name in ("learning_rate", "weight_decay", "warmup_ratio", "lora_dropout", "max_grad_norm"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if not self.learning_rate or not self.max_grad_norm or max(self.lora_dropout, self.warmup_ratio) >= 1:
            raise ValueError("Invalid learning rate, gradient clipping, warmup or dropout")
        if self.device not in ("cpu", "cuda") or self.decode != "greedy":
            raise ValueError("Expected cpu/cuda and greedy decoding")
        if type(self.gradient_checkpointing) is not bool:
            raise ValueError("gradient_checkpointing must be boolean")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _base(base_dir, settings):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.float32
    if settings.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return AutoModelForCausalLM.from_pretrained(
        str(base_dir.resolve()), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=dtype, attn_implementation="sdpa",
    ).to(settings.device)


def _codec(directory, catalogue, settings):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(directory.resolve()), local_files_only=True,
                                              trust_remote_code=False)
    return NameCodec(tokenizer, catalogue, max_drugs=settings.max_drugs)


@dataclass
class Bundle:
    model: object
    codec: NameCodec
    settings: SFTSettings


def load_bundle(base_dir, run_dir, catalogue, settings):
    from peft import PeftModel

    best = _read(run_dir / "best.json")
    adapter_dir = run_dir / "checkpoints" / f"epoch-{best['epoch']}"
    model = PeftModel.from_pretrained(_base(base_dir, settings), str(adapter_dir.resolve()),
                                     local_files_only=True, is_trainable=False)
    return Bundle(model.eval(), _codec(run_dir / "tokenizer", catalogue, settings), settings)


def predict_texts(bundle, texts):
    """The model only receives strings. Demographic IDs and gold are handled outside."""
    settings = bundle.settings
    model = bundle.model.eval()
    model.config.use_cache = True
    output = []
    for start in range(0, len(texts), settings.predict_batch):
        batch = texts[start:start + settings.predict_batch]
        rows = generate_names(model, bundle.codec, batch, settings.context_tokens, settings.answer_tokens)
        if len(rows) != len(batch):
            raise RuntimeError("Generation returned an incomplete batch")
        output.extend(rows)
    return output


def _memory(device):
    import torch

    if device == "cpu":
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def _batch(bundle, examples):
    data = collate_training(examples, bundle.codec.tokenizer.pad_token_id)
    return {key: tensor.to(bundle.settings.device) for key, tensor in data.items()}


def _probe(bundle, example, text):
    import torch

    if bundle.settings.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    began = perf_counter()
    model = bundle.model.train()
    model.config.use_cache = False
    loss = model(**_batch(bundle, [example])).loss
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                          max_norm=bundle.settings.max_grad_norm, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("No adapter gradient on the long-case probe")
    model.zero_grad(set_to_none=True)
    row, = predict_texts(bundle, [text])
    return {"sequence_tokens": len(example["input_ids"]), "loss": loss.item(),
            "gradient_norm": norm.item(), "generated_tokens": row["generated_tokens"],
            "finish_reason": row["finish_reason"], **_memory(bundle.settings.device),
            "seconds": perf_counter() - began}


def _lengths(values):
    values = sorted(values)
    return {"min": values[0], "p50": values[(len(values)-1)//2],
            "p95": values[math.ceil(.95*len(values))-1], "max": values[-1]}


def _validate(bundle, visits):
    start = perf_counter()
    rows = predict_texts(bundle, [v.text for v in visits])
    result = evaluate(visits, {v.visit_id: r["predicted_names"] for v, r in zip(visits, rows, strict=True)})
    return {"jaccard": result.averages.jaccard, "f1": result.averages.f1,
            "overall": result.averages.overall, "visits": result.n_visits,
            "patients": result.n_patients, "truncated": sum(r["status"] == "truncated" for r in rows),
            "predictions_sha256": digest(rows), "seconds": perf_counter() - start}


def _epoch(bundle, examples, targets, order, optimizer, scheduler, scaler):
    import torch

    began = perf_counter()
    s = bundle.settings
    model = bundle.model.train()
    model.config.use_cache = False
    weighted_loss = 0.
    steps = 0
    group_size = s.micro_batch * s.gradient_accumulation
    for start in range(0, len(order), group_size):
        group = order[start:start + group_size]
        total_targets = sum(targets[i] for i in group)
        optimizer.zero_grad(set_to_none=True)
        for batch_start in range(0, len(group), s.micro_batch):
            indices = group[batch_start:batch_start + s.micro_batch]
            data = _batch(bundle, [examples[i] for i in indices])
            loss = model(**data).loss
            n_targets = sum(targets[i] for i in indices)
            # Scale by supervised tokens, including a short final accumulation group.
            scaler.scale(loss * (n_targets / total_targets)).backward()
            weighted_loss += loss.detach().item() * n_targets
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                      s.max_grad_norm, error_if_nonfinite=not scaler.is_enabled())
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            scheduler.step()
            steps += 1
    if steps == 0 or not math.isfinite(weighted_loss):
        raise FloatingPointError("Epoch produced no finite training update")
    elapsed = perf_counter() - began
    tokens = sum(len(e["input_ids"]) for e in examples)
    return {"loss": weighted_loss / sum(targets), "optimizer_steps": steps, "exposures": len(examples),
            "tokens": tokens, "seconds": elapsed, "tokens_per_second": tokens / elapsed}


def fit(base_dir, run_dir, catalogue, train, validation, settings, seed):
    """Fit after the caller locks run_dir and verifies the immutable input fingerprints.

    Checkpoints commit at epoch/accumulation boundaries. Interrupted epochs replay from
    their first sample with the previous optimizer, scheduler and dropout RNG state.
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import get_linear_schedule_with_warmup, set_seed

    start = perf_counter()
    if not train or not validation or any(v.discharge_medications is None for v in [*train, *validation]):
        raise ValueError("Training and validation require nonempty, fully labelled splits")
    if {v.patient_id for v in train} & {v.patient_id for v in validation}:
        raise ValueError("Training and validation share patients")
    if (run_dir / "training.json").exists():
        raise FileExistsError("Training run already complete")
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    codec = _codec(base_dir, catalogue, settings)
    examples = [make_example(codec, v.text, v.discharge_medications, settings.context_tokens,
                             settings.answer_tokens) for v in train]
    targets = [sum(i != -100 for i in e["labels"]) for e in examples]
    prompts = [len(raw_prompt(codec.tokenizer, v.text)) for v in train]
    longest = max(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    signature = digest([str(base_dir.resolve()), catalogue, asdict(settings), seed,
                        [(v.visit_id, v.patient_id, e["input_ids"], e["labels"]) for v, e in zip(train, examples)],
                        [(v.visit_id, v.patient_id, v.text, sorted(v.discharge_medications)) for v in validation]])
    set_seed(seed)
    base = _base(base_dir, settings)
    epoch = 0
    while (checkpoints / f"epoch-{epoch+1}").is_dir():
        epoch += 1
    prev = checkpoints / f"epoch-{epoch}"
    if epoch:
        if _read(prev / "epoch.json")["signature"] != signature:
            raise ValueError("Checkpoint inputs or protocol differ from this run")
        model = PeftModel.from_pretrained(base, str(prev.resolve()), is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=settings.lora_r, lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        ))
    if settings.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bundle = Bundle(model, codec, settings)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or any(".lora_" not in n for n in trainable):
        raise RuntimeError("Unexpected trainable parameters")
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    total_steps = math.ceil(len(train) / (settings.micro_batch * settings.gradient_accumulation)) * settings.max_epochs_mixed
    warmup_steps = int(total_steps * settings.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=base.dtype == torch.float16)
    if epoch:
        state = torch.load(prev / "resume.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        if settings.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    else:
        codec.tokenizer.save_pretrained(run_dir / "tokenizer")
        probe = _probe(bundle, examples[longest], train[longest].text)
        write_json(run_dir / "pilot.json", {
            "train_raw_prompt_tokens": _lengths(prompts), "train_answer_tokens": _lengths(targets),
            "train_prompt_truncated": sum(p > settings.context_tokens - settings.answer_tokens for p in prompts),
            "long_case": probe,
        })
    for number in range(epoch+1, settings.max_epochs_mixed+1):
        order = list(range(len(train)))
        Random(seed + number).shuffle(order)
        if settings.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stats = _epoch(bundle, examples, targets, order, optimizer, scheduler, scaler)
        val = _validate(bundle, validation)
        info = {"epoch": number, "signature": signature, "train": stats, "validation": val,
                **_memory(settings.device)}
        staged = checkpoints / (".writing-" + uuid4().hex)
        staged.mkdir()
        model.save_pretrained(staged, safe_serialization=True, save_embedding_layers=False)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if settings.device == "cuda" else None},
                   staged / "resume.pt")
        write_json(staged / "epoch.json", info)
        # Windows may briefly hold a newly written safetensors file open for indexing.
        for attempt in range(6):
            try:
                staged.rename(checkpoints / f"epoch-{number}")
                break
            except PermissionError:
                if attempt == 5:
                    raise
                sleep(.1 * 2**attempt)
    history = [_read(checkpoints / f"epoch-{i}" / "epoch.json") for i in range(1, settings.max_epochs_mixed+1)]
    best = max(history, key=lambda h: h["validation"]["overall"])
    chosen = {"epoch": best["epoch"], "checkpoint": f"checkpoints/epoch-{best['epoch']}",
              "criterion": "validation CHIP overall, earliest epoch breaks ties", "validation": best["validation"]}
    write_json(run_dir / "best.json", chosen)
    result = {"seed": seed, "settings": asdict(settings), "dtype": str(base.dtype), "attention": "sdpa",
              "trainable_parameters": sum(p.numel() for p in trainable.values()),
              "total_parameters": sum(p.numel() for p in model.parameters()), "history": history,
              "best": chosen, "invocation_seconds": perf_counter() - start,
              "optimizer_steps": sum(h["train"]["optimizer_steps"] for h in history),
              "exposures": sum(h["train"]["exposures"] for h in history)}
    write_json(run_dir / "training.json", result)
    return result
