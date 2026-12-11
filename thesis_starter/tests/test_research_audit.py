import unittest

from thesis_starter.research.audit import _check_splits, _legacy_predictions


class FixedPreparationAuditTests(unittest.TestCase):
    def test_split_membership_and_input_text_must_match_raw_visits(self):
        rows = [{"patient_id": str(i), "visit_id": str(i), "text": f"诊断{i}"}
                for i in range(3)]
        splits = dict(zip(("train", "validation", "test"), ([r] for r in rows)))
        roster = [{"patient_id": r["patient_id"], "split": split}
                  for split, group in splits.items() for r in group]
        self.assertEqual(len(_check_splits(splits, list(reversed(rows)), roster)), 3)
        with self.assertRaisesRegex(ValueError, "assignment"):
            _check_splits(splits, rows, [*roster[:-1], {**roster[-1], "split": "train"}])
        with self.assertRaisesRegex(ValueError, "fields or membership"):
            _check_splits(splits, [{**rows[0], "text": ""}, *rows[1:]], roster)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _check_splits(splits, rows, [*roster, roster[0]])
        rows[1]["text"] = rows[0]["text"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            _check_splits(splits, rows, roster)

    def test_legacy_predictions_align_by_id_and_keep_empty_visits(self):
        gold = {"v1": {"patient_id": "p1"}, "v2": {"patient_id": "p2"}}
        saved = [{"visit_id": "v2", "frequency": ["乙", "甲"]},
                 {"visit_id": "v1", "frequency": []}]

        def adapt(rows):
            return list(_legacy_predictions(gold, rows, "frequency", ["甲", "乙"]))

        self.assertEqual([(r["patient_id"], r["predicted_names"]) for r in adapt(saved)],
                         [("p2", ["甲", "乙"]), ("p1", [])])
        for bad in (saved[:-1], [*saved, saved[0]],
                    [*saved, {"visit_id": "v3", "frequency": []}],
                    [{**saved[0], "frequency": ["甲", "甲"]}, saved[1]],
                    [{**saved[0], "frequency": ["丙"]}, saved[1]]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                adapt(bad)
