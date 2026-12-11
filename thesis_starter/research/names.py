"""Canonical Qwen drug-name targets, shared case prompts, and greedy decoding."""

from __future__ import annotations

from collections.abc import Collection, Sequence


PROTOCOL_VERSION = "catalogue-names-lines-v1"
PROMPT_INSTRUCTION = "根据本次出院诊断与现病史，预测此次实际记录的出院带药。只输出目录中的标准药名，每行一个。"


class NameCodec:
    """Native tokens for each name; a newline or EOS explicitly closes the name."""

    def __init__(self, tokenizer, catalogue: Sequence[str], max_drugs: int | None = None):
        self.tokenizer = tokenizer
        self.catalogue = tuple(catalogue)
        self.eos_id = tokenizer.eos_token_id
        self.max_drugs = len(catalogue) if max_drugs is None else max_drugs
        self.ranks = {name: i for i, name in enumerate(catalogue)}
        if not catalogue or len(self.ranks) != len(catalogue):
            raise ValueError("Expected a nonempty catalogue with unique names")
        if type(self.max_drugs) is not int or self.max_drugs < 1:
            raise ValueError("max_drugs must be a positive integer")
        special = set(tokenizer.all_special_ids)
        separator = tokenizer.encode("\n", add_special_tokens=False)
        if self.eos_id is None or len(separator) != 1 or separator[0] in special:
            raise ValueError("The name protocol requires an EOS and a single ordinary newline token")
        self.separator = separator[0]
        self.paths = {}
        self._terminals: dict[tuple[int, ...], int] = {}
        # As in CatalogDecoder, each edge indexes the largest rank reachable below it.
        self._branches: dict[tuple[int, ...], dict[int, int]] = {}
        for rank, name in enumerate(catalogue):
            if not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name:
                raise ValueError(f"Invalid drug name at catalogue rank {rank}")
            path = tuple(tokenizer.encode(name, add_special_tokens=False))
            if not path or self.separator in path or special.intersection(path) or path in self._terminals:
                raise ValueError(f"Ambiguous or reserved drug tokens at catalogue rank {rank}")
            self.paths[name] = path
            self._terminals[path] = rank
            for offset, token in enumerate(path):
                self._branches.setdefault(path[:offset], {})[token] = rank

    def encode_set(self, labels: Collection[str]) -> list[int]:
        if isinstance(labels, str) or not isinstance(labels, Collection):
            raise ValueError("Expected a collection of labelled drug names")
        names = set(labels)
        if len(names) > self.max_drugs or not names.issubset(self.ranks):
            raise ValueError("Target exceeds the frozen drug count or contains an unknown name")
        ids = []
        for name in sorted(names, key=self.ranks.__getitem__):
            if ids:
                ids.append(self.separator)
            ids.extend(self.paths[name])
        return [*ids, self.eos_id]

    def _scan(self, ids):
        """Read a full or partial suffix and retain only explicitly closed drug ranks."""
        closed = []
        prefix = ()
        last = -1
        done = False
        for token in ids:
            if done:
                raise ValueError("Tokens after EOS")
            if token == self.eos_id and not prefix and not closed:
                done = True
            elif token in (self.eos_id, self.separator):
                rank = self._terminals.get(prefix, -1)
                if rank <= last:
                    raise ValueError("Premature drug terminator")
                closed.append(rank)
                last, prefix = rank, ()
                done = token == self.eos_id
                if not done and (rank + 1 == len(self.catalogue) or len(closed) == self.max_drugs):
                    raise ValueError("Separator with no eligible next drug")
            elif self._branches.get(prefix, {}).get(token, -1) > last:
                prefix = (*prefix, token)
            else:
                raise ValueError("Invalid drug prefix or order")
        return closed, prefix, done

    def allowed(self, ids: Sequence[int]) -> list[int]:
        closed, prefix, done = self._scan(ids)
        if done:
            return []
        last = closed[-1] if closed else -1
        choices = [token for token, rank in self._branches.get(prefix, {}).items() if rank > last]
        rank = self._terminals.get(prefix, -1)
        if rank > last:
            choices.append(self.eos_id)
            if rank + 1 < len(self.catalogue) and len(closed) + 1 < self.max_drugs:
                choices.append(self.separator)
        elif not prefix and not closed:
            choices.append(self.eos_id)
        return sorted(choices)

    def decode_set(self, ids: Sequence[int]) -> list[str]:
        closed, _, done = self._scan(ids)
        if not done:
            raise ValueError("Missing EOS")
        return [self.catalogue[rank] for rank in closed]

    def prediction(self, suffix: Sequence[int], pad_id: int) -> dict:
        ids = list(suffix)
        if self.eos_id in ids:
            end = ids.index(self.eos_id) + 1
            if any(token != pad_id for token in ids[end:]):
                raise ValueError("Non-padding token after generation ended")
            ids = ids[:end]
        closed, _, done = self._scan(ids)
        return dict(predicted_names=[self.catalogue[rank] for rank in closed],
                    status="ok" if done else "truncated",
                    finish_reason="eos" if done else "length", generated_tokens=len(ids))


def raw_prompt(tokenizer, text: str) -> list[int]:
    messages = [{"role": "system", "content": PROMPT_INSTRUCTION}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def make_prompt(tokenizer, text: str, prompt_budget: int) -> list[int]:
    """Keep diagnosis first, then history head/tail. Measure every candidate in chat tokens."""
    full = raw_prompt(tokenizer, text)
    if len(full) <= prompt_budget:
        return full
    diagnosis, marker, history = text.partition("\n现病史：")
    header = diagnosis + marker if marker else ""
    content = history if marker else text
    head_only = False
    best = raw_prompt(tokenizer, header)
    if len(best) > prompt_budget:
        # The diagnosis alone exhausted the budget. Preserve its beginning.
        content, header, head_only = diagnosis, "", True
        best = raw_prompt(tokenizer, header)
    if len(best) > prompt_budget:
        raise ValueError("The fixed chat template exceeds the prompt token budget")
    low, high = 1, len(content)
    while low <= high:
        length = (low + high) // 2
        tail = 0 if head_only else length // 2
        kept = content[:length - tail] + (content[-tail:] if tail else "")
        attempt = raw_prompt(tokenizer, header + kept)
        if len(attempt) <= prompt_budget:
            best, low = attempt, length + 1
        else:
            high = length - 1
    return best


def make_example(codec: NameCodec, text: str, labels: Collection[str], context_tokens: int,
                 answer_tokens: int) -> dict[str, list[int]]:
    target = codec.encode_set(labels)
    if len(target) > answer_tokens:
        raise ValueError("Complete training target and EOS exceed the frozen answer budget")
    prompt = make_prompt(codec.tokenizer, text, context_tokens - answer_tokens)
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def _pad_rows(rows, pad_id, *, left=False):
    width = max(map(len, rows))
    ids, masks = [], []
    for row in rows:
        count = width - len(row)
        padding, mask = [pad_id] * count, [1] * len(row)
        ids.append(padding + row if left else row + padding)
        masks.append([0] * count + mask if left else mask + [0] * count)
    return ids, masks


def collate_training(examples, pad_id: int):
    import torch

    ids, masks = _pad_rows([row["input_ids"] for row in examples], pad_id)
    labels, _ = _pad_rows([row["labels"] for row in examples], -100)
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks),
            "labels": torch.tensor(labels)}


def generate_names(model, codec: NameCodec, texts: Sequence[str], context_tokens: int,
                   answer_tokens: int) -> list[dict]:
    import torch
    from transformers import GenerationConfig

    if not texts:
        return []
    pad_id = codec.tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Batch generation requires a padding token")
    prompts = [make_prompt(codec.tokenizer, text, context_tokens - answer_tokens) for text in texts]
    ids, masks = _pad_rows(prompts, pad_id, left=True)
    width = len(ids[0])

    def next_tokens(batch_id, sequence):
        suffix = sequence[width:].tolist()
        # Transformers still invokes processors for finished rows of an active batch.
        return [pad_id] if codec.eos_id in suffix else codec.allowed(suffix)

    gen_config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                  pad_token_id=pad_id, eos_token_id=codec.eos_id,
                                  max_new_tokens=answer_tokens)
    model.eval()
    with torch.inference_mode():
        sequences = model.generate(input_ids=torch.tensor(ids, device=model.device),
                                   attention_mask=torch.tensor(masks, device=model.device),
                                   generation_config=gen_config, use_model_defaults=False,
                                   prefix_allowed_tokens_fn=next_tokens)
    return [codec.prediction(row, pad_id) for row in sequences[:, width:].tolist()]
