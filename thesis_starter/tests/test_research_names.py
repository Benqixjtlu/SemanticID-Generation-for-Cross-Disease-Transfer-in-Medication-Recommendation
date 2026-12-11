"""Synthetic checks of the token-level name protocol and prompt boundary."""

from importlib.util import find_spec
from itertools import combinations
import unittest

from thesis_starter.research.names import (
    NameCodec, collate_training, generate_names, make_example, make_prompt, raw_prompt,
)


class CharacterTokenizer:
    eos_token_id = 1
    pad_token_id = 0
    all_special_ids = [0, 1]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) + 2 for char in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        assert [item["role"] for item in messages] == ["system", "user"]
        text = "<系统>" + messages[0]["content"] + "<病例>" + messages[1]["content"] + "<助手>"
        return self.encode(text, add_special_tokens=False)


class NamesTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.codec = NameCodec(self.tokenizer, ["药甲片", "药", "药甲", "药乙", "丙"])

    def test_all_subsets_have_legal_tokens_and_round_trip_in_catalogue_order(self):
        for size in range(6):
            for subset in combinations(self.codec.catalogue, size):
                with self.subTest(subset=subset):
                    ids = self.codec.encode_set(list(reversed(subset)) + list(subset))
                    for pos, target in enumerate(ids):
                        self.assertIn(target, self.codec.allowed(ids[:pos]))
                    self.assertEqual(self.codec.allowed(ids), [])
                    self.assertEqual(self.codec.decode_set(ids), list(subset))

    def test_terminal_name_can_stop_or_extend_to_a_higher_rank(self):
        codec = self.codec
        path = codec.paths["药"]
        self.assertEqual(set(codec.allowed(path)),
                         {codec.eos_id, codec.separator, *[ord(c) + 2 for c in "甲乙"]})
        past_drug = [*codec.paths["药甲"], codec.separator]
        # The shorter eligible terminal is already behind us; the longer one still works.
        self.assertEqual(codec.allowed([*past_drug, *path]), [ord("乙") + 2])
        self.assertNotIn(codec.eos_id, codec.allowed(past_drug))

    def test_illegal_sequences_and_unknown_or_overlength_targets_fail(self):
        c = self.codec
        repeat = [*c.paths["药乙"], c.separator, *c.paths["药乙"], c.eos_id]
        backwards = [*c.paths["药甲"], c.separator, *c.paths["药"], c.eos_id]
        for ids in ([c.separator], [66], [c.eos_id, c.eos_id], c.paths["丙"],
                    repeat, backwards, [*c.paths["丙"], c.separator, c.eos_id],
                    [*c.paths["药"], c.separator, c.eos_id]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                c.decode_set(ids)
        limited = NameCodec(self.tokenizer, ["甲", "乙"], max_drugs=1)
        self.assertEqual(limited.allowed(limited.paths["甲"]), [limited.eos_id])
        for invalid in (["未收录"], ["甲", "乙"], "甲", None):
            with self.assertRaises(ValueError):
                limited.encode_set(invalid)

    def test_rejects_name_collisions_or_reserved_tokens(self):
        for names in (["药", "药"], ["药\n丙"], [""]):
            with self.assertRaises(ValueError):
                NameCodec(self.tokenizer, names)
        self.tokenizer.encode = lambda text, **kw: [10] if text == "\n" else [55]
        with self.assertRaises(ValueError):
            NameCodec(self.tokenizer, ["甲", "乙"])

    def test_truncation_only_keeps_explicitly_closed_names(self):
        c = self.codec
        partial = [*c.paths["药甲片"], c.separator, *c.paths["药"]]
        self.assertEqual(c.prediction(partial, 0), dict(predicted_names=["药甲片"],
                         status="truncated", finish_reason="length", generated_tokens=len(partial)))
        self.assertEqual(c.prediction([c.eos_id, 0, 0], 0),
                         dict(predicted_names=[], status="ok", finish_reason="eos", generated_tokens=1))
        with self.assertRaises(ValueError):
            c.prediction([c.eos_id, *c.paths["药"]], 0)

    def test_common_chat_and_fixed_prompt_budget_preserve_both_history_ends(self):
        header = "出院诊断：测试\n现病史："
        history = "甲乙丙丁戊己庚辛"
        text = header + history
        budget = len(raw_prompt(self.tokenizer, header)) + 4
        prompt = make_prompt(self.tokenizer, text, budget)
        self.assertEqual(prompt, raw_prompt(self.tokenizer, header + "甲乙庚辛"))
        answer_budget = 12
        example = make_example(self.codec, text, ["药乙"], budget + answer_budget, answer_budget)
        self.assertEqual(example["input_ids"], prompt + self.codec.encode_set(["药乙"]))
        self.assertEqual(example["labels"], [-100] * len(prompt) + self.codec.encode_set(["药乙"]))
        self.assertEqual(example["labels"][-1], self.codec.eos_id)
        with self.assertRaises(ValueError):
            make_example(self.codec, text, ["药乙"], 128, 1)
        with self.assertRaises(ValueError):
            make_prompt(self.tokenizer, text, 2)

    @unittest.skipUnless(find_spec("torch"), "ML environment required")
    def test_right_padding_and_attention_are_independent_of_token_id(self):
        empty = make_example(self.codec, "甲", [], 160, 12)
        other = make_example(self.codec, "另一种合成病例", ["丙"], 160, 12)
        # Some causal tokenizers pad with EOS. The real terminal must still train.
        batch = collate_training([empty, other], self.codec.eos_id)
        length = len(empty["labels"])
        self.assertEqual(batch["labels"][0, length - 1].item(), self.codec.eos_id)
        self.assertTrue((batch["labels"][0, length:] == -100).all())
        self.assertTrue((batch["attention_mask"][0, :length] == 1).all())
        self.assertTrue((batch["attention_mask"][0, length:] == 0).all())

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "ML environment required")
    def test_batch_uses_left_padding_and_independent_suffixes_after_an_early_eos(self):
        import torch

        case = self

        class ScriptedModel:
            device = "cpu"

            def eval(self):
                return self

            def generate(self, input_ids, attention_mask, generation_config, prefix_allowed_tokens_fn,
                         use_model_defaults):
                case.assertEqual(attention_mask[0, 0].item(), 0)
                case.assertEqual(attention_mask[:, -1].tolist(), [1, 1])
                case.assertFalse(generation_config.do_sample)
                case.assertFalse(use_model_defaults)
                for step in zip([1, 0, 0], case.codec.encode_set(["药乙"])):
                    for index, token in enumerate(step):
                        case.assertIn(token, prefix_allowed_tokens_fn(index, input_ids[index]))
                    input_ids = torch.cat([input_ids, torch.tensor(step)[:, None]], dim=1)
                return input_ids

        predictions = generate_names(ScriptedModel(), self.codec, ["短", "较长的病例"], 160, 12)
        self.assertEqual([row["predicted_names"] for row in predictions], [[], ["药乙"]])
        self.assertEqual([row["generated_tokens"] for row in predictions], [1, 3])
