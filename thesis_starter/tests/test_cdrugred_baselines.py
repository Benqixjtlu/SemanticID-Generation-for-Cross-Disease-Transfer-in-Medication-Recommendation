"""在虚构病历上核对基线的标签边界、阈值选择与逐次住院评分。"""

import unittest
from importlib.util import find_spec

from thesis_starter.cdrugred_baselines import benchmark
from thesis_starter.evaluation import score_visit


def row(visit_id, text, labels, patient_id=None):
    return {
        "visit_id": visit_id,
        "patient_id": patient_id or visit_id,
        "text": text,
        "labels": labels,
    }


@unittest.skipUnless(find_spec("sklearn"), "CDrugRed text baseline requires scikit-learn")
class BenchmarkTests(unittest.TestCase):
    def test_train_only_features_and_labels_and_test_scores(self):
        catalogue = ["共同", "甲", "乙", "未见"]
        train = [
            row(f"a{i}", "星星月亮", ["共同", "甲"]) for i in range(12)
        ] + [
            row(f"b{i}", "花草树木", ["共同", "乙"]) for i in range(12)
        ]
        validation = [
            row("v1", "星星月亮", ["共同", "甲"]),
            row("v2", "花草树木", ["共同", "乙"]),
        ]
        test = [
            row("t1", "花草树木", ["未见"], "p"),
            row("t2", "星星月亮", ["共同", "甲"], "p"),
        ]
        splits = {"train": train, "validation": validation, "test": test}
        summary, predictions = benchmark(splits, catalogue)
        self.assertEqual([prediction["visit_id"] for prediction in predictions], ["t1", "t2"])
        self.assertEqual(predictions[0]["tfidf_logistic"], ["共同", "乙"])
        self.assertEqual(predictions[1]["tfidf_logistic"], ["共同", "甲"])
        for name in ("frequency", "tfidf_logistic"):
            metrics = summary[name]["test"]
            self.assertEqual(metrics["n_visits"], 2)
            self.assertEqual(metrics["n_patients"], 1)
            self.assertNotIn("未见", predictions[0][name])
            scores = [score_visit(t["labels"], p[name]) for t, p in zip(test, predictions)]
            self.assertAlmostEqual(metrics["mean_jaccard"], sum(s.jaccard for s in scores) / 2)
            self.assertAlmostEqual(metrics["mean_f1"], sum(s.f1 for s in scores) / 2)
            self.assertAlmostEqual(metrics["chip_score"], sum(s.overall for s in scores) / 2)
        # 单独更换测试金标，只能改变测试分数。
        changed_test = [dict(t, labels=[]) for t in test]
        second, again = benchmark(dict(splits, test=changed_test), catalogue)
        self.assertEqual(again, predictions)
        self.assertEqual(second["frequency"]["selected_k"], summary["frequency"]["selected_k"])
        self.assertEqual(
            second["tfidf_logistic"]["selected_threshold"],
            summary["tfidf_logistic"]["selected_threshold"],
        )

    def test_empty_input_empty_prediction_and_single_class_labels(self):
        splits = {
            "train": [row("a", "", []), row("b", "", [])],
            "validation": [row("v", "留出文字", [])],
            "test": [row("x", "", []), row("y", "未见文字", ["甲"])],
        }
        summary, predictions = benchmark(splits, ["甲"])
        for name in ("frequency", "tfidf_logistic"):
            self.assertEqual([p[name] for p in predictions], [[], []])
            self.assertEqual(summary[name]["test"]["n_both_empty"], 1)
            self.assertEqual(summary[name]["test"]["chip_score"], 0.5)

