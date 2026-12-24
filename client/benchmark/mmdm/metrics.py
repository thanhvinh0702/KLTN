"""Score individual MMDM predictions and aggregate calibration metrics."""

from statistics import fmean

from .adapter import option_ids, read_probabilities

LABELS = {"categorical_hard", "set_hard", "categorical_soft", "stochastic_ordinal_score"}


def score_answer(row: dict, answer: dict) -> dict:
    ids = option_ids(row)
    probabilities = read_probabilities(row, answer)
    ranked = sorted(range(len(ids)), key=probabilities.__getitem__, reverse=True)
    result = {"probabilities": dict(zip(ids, probabilities))}
    label = row["label_semantics"]

    if label == "set_hard":
        correct = set(row["correct_option_ids"])
        n = len(correct)
        selected = [ids[i] for i in ranked[:n]]
        tied_at_cutoff = 0 < n < len(ranked) and probabilities[ranked[n - 1]] == probabilities[ranked[n]]
        result.update(
            top_n_option_ids=selected,
            correct=set(selected) == correct and not tied_at_cutoff,
        )
    elif label == "categorical_hard":
        selected = answer["choice"] if row["task"] == "choice" else ids[ranked[0]]
        if selected not in ids:
            raise ValueError("Response choice is not an option ID")
        result.update(
            selected_option_id=selected,
            correct=selected in row["correct_option_ids"],
            confidence=probabilities[ids.index(selected)],
        )
    else:
        result["brier_score"] = sum(
            (prediction - target) ** 2
            for prediction, target in zip(probabilities, row["gold"], strict=True)
        )
    return result


def expected_calibration_error(pairs: list[tuple[float, bool]], bins: int = 10) -> float | None:
    if not pairs:
        return None
    counts = [0] * bins
    confidence_sums = [0.0] * bins
    correct_sums = [0] * bins
    for confidence, correct in pairs:
        index = min(int(confidence * bins), bins - 1)
        counts[index] += 1
        confidence_sums[index] += confidence
        correct_sums[index] += correct
    return sum(
        abs(confidence - correct)
        for confidence, correct in zip(confidence_sums, correct_sums)
    ) / sum(counts)


def mean_or_none(values: list) -> float | None:
    return fmean(values) if values else None
