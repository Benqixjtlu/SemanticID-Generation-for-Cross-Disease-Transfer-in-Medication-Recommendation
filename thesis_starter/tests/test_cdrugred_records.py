import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from thesis_starter.cdrugred_records import load_catalogue, load_visits


class CDrugRedRecordsTests(unittest.TestCase):
    """All visit contents and identifiers below are invented test fixtures."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "visits.jsonl"
        self.catalogue = ["示例药甲", "示例药乙片", "示例药乙胶囊"]
        self.row = {
            "患者序号": 1, "就诊标识": "fictional-visit", "出院诊断": ["甲病", None, "乙病"],
            "现病史": "长期服用示例药甲。出院带药：示例药乙片\n示例药乙胶囊。\n既往史：曾入院。",
            "诊疗过程描述": "不应进入输入", "出院带药列表": ["示例药乙片", "示例药乙片"],
        }

    def read(self, *rows, labelled=True):
        self.path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8-sig")
        return load_visits(self.path, self.catalogue, labelled=labelled)

    def test_preserve_names_order_and_label_independent_redaction(self):
        self.path.write_text(json.dumps(self.catalogue), encoding="utf-8-sig")
        self.assertEqual(load_catalogue(self.path), self.catalogue)
        rows, audit = self.read(
            self.row, {**self.row, "就诊标识": "other", "出院带药列表": ["示例药甲"]},
        )
        self.assertEqual(rows[0]["text"], rows[1]["text"])
        self.assertEqual(rows[0]["text"], "出院诊断：甲病；乙病\n现病史：长期服用示例药甲。\n既往史：曾入院。")
        self.assertEqual(rows[0]["labels"], ["示例药乙片"])
        self.assertEqual(rows[1]["labels"], ["示例药甲"])
        self.assertEqual(audit["redacted_visits"], 2)
        self.assertEqual(audit["duplicate_labels_removed"], 1)
        self.assertEqual(audit["empty_secondary_diagnoses_removed"], 2)
        self.assertEqual(audit["patients"], 1)

    def test_current_discharge_and_previous_hospitalizations(self):
        history = "上次住院，出院带药：示例药甲。上次出院后继续服用示例药乙片。"
        current, audit = self.read({**self.row, "现病史": history + "症状稳定，本次出院时给予示例药乙胶囊。"})
        self.assertEqual(current[0]["text"].split("现病史：")[1], history + "症状稳定，")
        self.assertEqual(audit["redacted_spans"], 1)
        hidden, audit = self.read({**self.row, "现病史": history, "出院带药列表": []}, labelled=False)
        self.assertIsNone(hidden[0]["labels"])
        self.assertIn(history, hidden[0]["text"])
        self.assertEqual(audit["redacted_visits"], 0)
        self.assertEqual(audit["unlabelled_rows"], 1)

    def test_missing_primary_is_not_imputed_from_secondary(self):
        rows, audit = self.read({
            **self.row, "出院诊断": [None, "乙病", "出院带药列表：", "示例药乙片"], "现病史": None,
        })
        self.assertEqual(rows[0]["primary_diagnosis"], "")
        self.assertEqual(rows[0]["diagnoses"], ["乙病"])
        self.assertNotIn("示例药", rows[0]["text"])
        self.assertEqual(audit["missing_primary_rows"], 1)
        self.assertEqual(audit["missing_history_rows"], 1)

    def test_unmatched_labels_missing_supervision_and_duplicate_ids_raise(self):
        for values, message in [
            ({"出院带药列表": ["示例药乙"]}, "无法匹配"),
            ({"出院带药列表": []}, "缺少训练集"),
            ({"出院带药列表": None}, "缺少训练集"),
            ({"就诊标识": " "}, "缺少有效"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.read({**self.row, **values})
        with self.assertRaisesRegex(ValueError, "重复") as error:
            self.read(self.row, self.row)
        self.assertNotIn(self.row["就诊标识"], str(error.exception))
        with self.assertRaisesRegex(ValueError, "无标签分区"):
            self.read(self.row, labelled=False)
