"""MMDM request mapping and scoring for the shared benchmark runner."""

from collections import Counter

from .adapter import QUESTION_NAME, build_question
from .metrics import LABELS, expected_calibration_error, mean_or_none, score_answer


class MMDMBenchmark:
    name = "mmdm"

    def metadata(self, row: dict) -> dict:
        return {
            "id": row.get("id"),
            "task": row.get("task"),
            "label_semantics": row.get("label_semantics"),
        }

    def build_request(self, row: dict) -> dict:
        if row.get("label_semantics") not in LABELS:
            raise ValueError("Unsupported or missing label_semantics")
        return {"state": row["state"], "questions": {QUESTION_NAME: build_question(row)}}

    def score(self, row: dict, response: dict) -> dict:
        return score_answer(row, response["answers"][QUESTION_NAME])

    def summarize(self, records: list[dict]) -> dict:
        single = [r for r in records if r["label_semantics"] == "categorical_hard"]
        sets = [r for r in records if r["label_semantics"] == "set_hard"]
        soft = [r for r in records if r["label_semantics"] in {"categorical_soft", "stochastic_ordinal_score"}]
        scored_soft = [r["brier_score"] for r in soft if "brier_score" in r]
        calibration = [(r["confidence"], r["correct"]) for r in single if "confidence" in r]
        return {
            "task_counts": dict(Counter(r["task"] or "unknown" for r in records)),
            "accuracy": mean_or_none([r.get("correct", False) for r in single]),
            "accuracy_samples": len(single),
            "exact_top_n_match": mean_or_none([r.get("correct", False) for r in sets]),
            "exact_top_n_samples": len(sets),
            "ece": expected_calibration_error(calibration),
            "ece_bins": 10,
            "ece_samples": len(calibration),
            "brier_score": mean_or_none(scored_soft),
            "brier_coverage": len(scored_soft) / len(soft) if soft else None,
            "brier_samples": len(scored_soft),
        }
