"""Exercise the local training and reload paths with a tiny random Qwen and invented visits."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from ..data import Visit
from ..evaluation import evaluate
from .names import PROMPT_INSTRUCTION
from .training import SFTSettings, digest, fit, load_bundle, predict_texts


CATALOGUE = ["甲", "乙"]


def visits(group, repeats):
    examples = []
    for i in range(repeats):
        for sign, drug in zip(["红", "蓝"], CATALOGUE, strict=True):
            text = f"出院诊断：{sign}\n现病史：" + sign * 12
            examples.append(Visit(f"{group}-{sign}-{i}", f"{group}-{sign}-{i}", sign, text, frozenset([drug])))
    return examples


def create_tiny_base(path, seed):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

    special = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"]
    alphabet = set(PROMPT_INSTRUCTION + "systemuserassistant出院诊断：红蓝现病史甲乙\n")
    vocab = {s: i for i, s in enumerate(special + sorted(alphabet))}
    tokens = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokens.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tokens.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens, pad_token=special[0],
                                        unk_token=special[1], eos_token=special[3],
                                        additional_special_tokens=[special[2]])
    tokenizer.chat_template = ("{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' "
                               "+ m.content + '<|im_end|>\\n' }}{% endfor %}"
                               "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")
    tokenizer.save_pretrained(path)
    set_seed(seed)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256, tie_word_embeddings=True,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    Qwen2ForCausalLM(config).save_pretrained(path, safe_serialization=True)


def replay(root):
    import torch

    torch.set_num_threads(1)
    run_dir = root / "run"
    training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    bundle = load_bundle(root / "base", run_dir, CATALOGUE, SFTSettings(**training["settings"]))
    validation = visits("validation", 1)
    rows = predict_texts(bundle, [v.text for v in validation])
    if digest(rows) != training["best"]["validation"]["predictions_sha256"]:
        raise AssertionError("Reloaded adapter differs from the pre-save validation predictions")
    predictions = [{"source_namespace": "synthetic", "split": "validation", "visit_id": v.visit_id,
                    "patient_id": v.patient_id, **r} for v, r in zip(validation, rows, strict=True)]
    path = root / "predictions.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    scores = evaluate(validation, {r["visit_id"]: r["predicted_names"] for r in reversed(saved)})
    if scores.averages.overall != 1 or any(r["finish_reason"] != "eos" for r in saved):
        raise AssertionError("Tiny Qwen did not learn both synthetic associations and EOS")
    report = {"result_type": "synthetic", "run_kind": "smoke", "fresh_process_predictions_match": True,
              "best_epoch": training["best"]["epoch"], "validation_scores": asdict(scores)}
    (root / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_smoke(root):
    import torch

    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    create_tiny_base(root / "base", seed=17)
    settings = SFTSettings(context_tokens=160, answer_tokens=8, max_drugs=2,
                           max_epochs_mixed=16, micro_batch=2, gradient_accumulation=1,
                           learning_rate=.008, lora_r=16, lora_alpha=32, lora_dropout=0.,
                           gradient_checkpointing=False, device="cpu", predict_batch=2)
    fit(root / "base", root / "run", CATALOGUE, visits("train", 8), visits("validation", 1), settings, 17)
    subprocess.run([sys.executable, "-X", "utf8", "-m", "thesis_starter.research.synthetic_smoke",
                    "--output-dir", str(root.resolve()), "--replay"], check=True,
                   cwd=Path(__file__).resolve().parents[2],
                   env=dict(os.environ, HF_HUB_OFFLINE="1"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay", action="store_true", help="Replay an already trained synthetic run")
    args = parser.parse_args()
    (replay if args.replay else run_smoke)(args.output_dir)
