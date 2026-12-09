"""Read the CHIP 2025 candidate list and visit JSONL without exposing record text in errors."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re


def load_catalogue(path: str | Path) -> list[str]:
    """Preserve the official label spelling and order, including dosage forms."""
    names = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(names, list) or not names or any(
        not isinstance(name, str) or not name.strip() for name in names
    ):
        raise ValueError("候选药物目录必须是非空药名数组")
    if len(set(names)) != len(names):
        raise ValueError("候选药物目录有重复药名")
    return names


# A named discharge section or an explicit prescription for the current discharge.
# Narrative descriptions of a patient's medication history remain usable input.
_SECTION = r"出院(?:带药(?:列表|清单)?|(?:后)?(?:用药|药物)(?:列表|清单|方案)?|处方|医嘱)"
_DISCHARGE_START = re.compile(
    r"(?:本次(?:住院)?|此次(?:住院)?|今日|今天)\s*出院(?:带药|用药|处方|医嘱|"
    r"(?:后|时)?(?:予以|给予|开具|嘱|继续服用|继续口服|口服|予))"
    r"|(?:^|(?<=[\s。；;！!？?，,]))[【\[]?\s*" + _SECTION
    + r"\s*(?:[：:】\]]|如下|为|(?=\n|$))",
    re.MULTILINE,
)
_NEW_SECTION = re.compile(
    r"(?:^|(?<=[\s。；;！!？?]))[【\[]?\s*"
    r"(?:现病史|既往史|主诉|入院情况|出院诊断|既往用药(?:史)?|既往住院史|体格检查)"
    r"\s*(?:[：:】\]])",
    re.MULTILINE,
)
_PAST_ADMISSION = re.compile(
    r"(?:上次|前次|此前|既往|曾|去年|前年|[数半一二三四五六七八九十\d]+[天日周月年]前)"
    r"[^。！？!?\n]{0,60}(?:住院|入院|出院|就诊|治疗)[^。！？!?\n]{0,30}$"
)


def _redact(text: str) -> tuple[str, int]:
    parts = []
    cursor = 0
    count = 0
    for match in _DISCHARGE_START.finditer(text):
        if match.start() < cursor:
            continue
        # “上次住院，出院带药：...” refers to an earlier encounter.
        if not match.group().lstrip().startswith(("本次", "此次", "今日", "今天")):
            if _PAST_ADMISSION.search(text[max(0, match.start() - 100):match.start()]):
                continue
        parts.append(text[cursor:match.start()])
        next_section = _NEW_SECTION.search(text, match.end())
        cursor = next_section.start() if next_section else len(text)
        count += 1
    parts.append(text[cursor:])
    return "".join(parts).strip(), count


def _identifier(row: dict, key: str, number: int) -> str:
    value = row.get(key)
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"第 {number} 行缺少有效的{key}")
    return str(value).strip()


def load_visits(
    path: str | Path, catalogue: Sequence[str], *, labelled: bool
) -> tuple[list[dict], dict]:
    """Read one official split. A hidden list becomes None, never a negative example."""
    candidates = set(catalogue)
    visits = []
    visit_ids: set[str] = set()
    patient_ids: set[str] = set()
    audit = dict(
        rows=0, patients=0, unlabelled_rows=0, missing_history_rows=0,
        missing_primary_rows=0, empty_secondary_diagnoses_removed=0,
        duplicate_labels_removed=0, redacted_visits=0, redacted_spans=0,
    )
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"第 {number} 行不是有效的 JSON") from None
            if not isinstance(row, dict):
                raise ValueError(f"第 {number} 行必须是就诊对象")
            patient_id = _identifier(row, "患者序号", number)
            visit_id = _identifier(row, "就诊标识", number)
            if visit_id in visit_ids:
                raise ValueError(f"第 {number} 行的就诊标识重复")
            visit_ids.add(visit_id)
            patient_ids.add(patient_id)

            diagnosis_items = row.get("出院诊断")
            if not isinstance(diagnosis_items, list):
                raise ValueError(f"第 {number} 行的出院诊断必须为数组")
            diagnoses = []
            primary = ""
            diagnosis_masks = 0
            for index, item in enumerate(diagnosis_items):
                if item is not None and not isinstance(item, str):
                    raise ValueError(f"第 {number} 行的出院诊断项目类型无效")
                diagnosis, masked = _redact(item or "")
                diagnosis_masks += masked
                if index == 0:
                    primary = diagnosis
                if diagnosis:
                    diagnoses.append(diagnosis)
                elif index > 0 and not masked:
                    audit["empty_secondary_diagnoses_removed"] += 1
                if masked:
                    # A pasted prescription can continue as separate array entries.
                    break
            audit["missing_primary_rows"] += int(not primary)
            history = row.get("现病史")
            if history is not None and not isinstance(history, str):
                raise ValueError(f"第 {number} 行的现病史字段类型无效")
            audit["missing_history_rows"] += int(not (history or "").strip())
            history, history_masks = _redact(history or "")
            masks = diagnosis_masks + history_masks
            audit["redacted_visits"] += int(masks > 0)
            audit["redacted_spans"] += masks

            raw_labels = row.get("出院带药列表")
            if labelled:
                if not isinstance(raw_labels, list) or not raw_labels:
                    raise ValueError(f"第 {number} 行缺少训练集出院带药标签")
                if any(not isinstance(name, str) or name not in candidates for name in raw_labels):
                    raise ValueError(f"第 {number} 行含有无法匹配候选目录的药名")
                labels = list(dict.fromkeys(raw_labels))
                audit["duplicate_labels_removed"] += len(raw_labels) - len(labels)
            else:
                if raw_labels is not None and raw_labels != []:
                    raise ValueError(f"第 {number} 行在无标签分区中包含非空带药字段")
                labels = None
                audit["unlabelled_rows"] += 1
            text = "出院诊断：" + "；".join(diagnoses) + "\n现病史：" + history
            visits.append(dict(
                patient_id=patient_id, visit_id=visit_id, primary_diagnosis=primary,
                diagnoses=diagnoses, text=text, labels=labels,
            ))
    audit["rows"] = len(visits)
    audit["patients"] = len(patient_ids)
    return visits, audit
