"""CDrugRed 混合病种基线，用训练集拟合、验证集定参、测试集计分。"""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from .evaluation import score_visit


def _metrics(rows, predictions):
    scores = [
        score_visit(row["labels"], prediction)
        for row, prediction in zip(rows, predictions, strict=True)
    ]
    mean_jaccard = fmean(score.jaccard for score in scores)
    mean_f1 = fmean(score.f1 for score in scores)
    return {
        "n_visits": len(rows),
        "n_patients": len({row["patient_id"] for row in rows}),
        "n_both_empty": sum(
            not row["labels"] and not prediction
            for row, prediction in zip(rows, predictions, strict=True)
        ),
        "mean_jaccard": mean_jaccard,
        "mean_f1": mean_f1,
        "chip_score": (mean_jaccard + mean_f1) / 2,
    }


def _text_probabilities(train, held_out, catalogue, train_labels):
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    if any(len(row["text"].strip()) >= 2 for row in train):
        vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), max_features=30_000, sublinear_tf=True
        )
        train_matrix = vectorizer.fit_transform(row["text"] for row in train)
        held_out_matrix = vectorizer.transform(row["text"] for row in held_out)
    else:
        # 无可用字符片段时保留截距，验证/测试文本也不会产生新的特征。
        train_matrix = csr_matrix((len(train), 1), dtype=float)
        held_out_matrix = csr_matrix((len(held_out), 1), dtype=float)

    probabilities = np.zeros((len(held_out), len(catalogue)), dtype=np.float32)
    for column, drug in enumerate(catalogue):
        target = np.fromiter((drug in labels for labels in train_labels), dtype=np.int8)
        positives = int(target.sum())
        if positives == len(train):
            probabilities[:, column] = 1
        elif positives:
            # 逐药拟合并立即预测，避免同时保存数百份稠密分类器权重。
            classifier = LogisticRegression(solver="liblinear", dual=True, random_state=42)
            classifier.fit(train_matrix, target)
            probabilities[:, column] = classifier.predict_proba(held_out_matrix)[:, 1]
    return probabilities


def _above_threshold(probabilities, catalogue, threshold):
    return [
        [catalogue[column] for column in (row >= threshold).nonzero()[0]]
        for row in probabilities
    ]


def benchmark(splits: dict[str, list[dict]], catalogue: list[str]) -> tuple[dict, list[dict]]:
    """两种基线分别以验证集 CHIP 风格总分选参，返回汇总和逐测试就诊药名。"""
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    if not all((train, validation, test)):
        raise ValueError("train, validation, and test each require labeled visits.")
    if not catalogue or len(catalogue) != len(set(catalogue)):
        raise ValueError("The catalogue must contain unique medication names.")

    train_labels = [set(row["labels"]) for row in train]
    counts = Counter(drug for labels in train_labels for drug in labels)
    ranking = sorted((drug for drug in catalogue if counts[drug]), key=lambda drug: -counts[drug])
    # 仅在训练中出现的药参与高频预测。频数并列按原目录顺序，分数并列取更小的 k。
    frequency_candidates = (
        (k, _metrics(validation, [ranking[:k]] * len(validation)))
        for k in range(min(20, len(ranking)) + 1)
    )
    best_k, freq_validation = max(frequency_candidates, key=lambda pair: pair[1]["chip_score"])

    # 这里只读取留出病历的输入文本。概率先缓存，以便逐药释放模型；
    # 选择阈值只读取 validation 对应的概率与标签。
    probabilities = _text_probabilities(train, validation + test, catalogue, train_labels)
    validation_probs = probabilities[:len(validation)]
    # 从高到低枚举，所以验证分数并列时取较高阈值。
    thresholds = (0.95, 0.8, 0.65, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.075, 0.05, 0.025, 0.01)
    text_candidates = (
        (t, _metrics(validation, _above_threshold(validation_probs, catalogue, t)))
        for t in thresholds
    )
    best_threshold, text_validation = max(text_candidates, key=lambda pair: pair[1]["chip_score"])

    frequency_predictions = [ranking[:best_k] for _ in test]
    text_predictions = _above_threshold(probabilities[len(validation):], catalogue, best_threshold)
    summary = {
        "frequency": {
            "selected_k": best_k, "validation": freq_validation,
            "test": _metrics(test, frequency_predictions),
        },
        "tfidf_logistic": {
            "selected_threshold": best_threshold, "validation": text_validation,
            "test": _metrics(test, text_predictions),
        },
    }
    predictions = [
        {"visit_id": row["visit_id"], "frequency": freq, "tfidf_logistic": text}
        for row, freq, text in zip(test, frequency_predictions, text_predictions, strict=True)
    ]
    return summary, predictions
