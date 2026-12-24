"""Translate MMDM rows and System One answers for evaluation."""

from math import isclose

TASKS = ("choice", "multichoice", "noul", "score")
QUESTION_NAME = "decision"


def build_question(row: dict) -> dict:
    task = row["task"]
    if task not in TASKS:
        raise ValueError(f"Unsupported MMDM task: {task}")

    question = {"type": task, "instructions": row["question"]}
    options = row["options"]
    if task == "noul":
        question["criteria"] = {
            option["name"].casefold(): option.get("criteria") for option in options
        }
        return question

    descriptions = [
        f'{option["name"]}: {option["criteria"]}' if option.get("criteria") else option["name"]
        for option in options
    ]
    if task == "score":
        question["criteria"] = descriptions
    else:
        # MMDM multichoice is scored from the full choice distribution.
        question["type"] = "choice"
        question["criteria"] = dict(zip(option_ids(row), descriptions))
    return question


def option_ids(row: dict) -> list[str]:
    return [option["id"] for option in row["options"]]


def read_probabilities(row: dict, answer: dict) -> list[float]:
    ids = option_ids(row)
    task = row["task"]
    if task == "noul":
        yes = _probability(answer["noul"])
        return [yes if option["name"].casefold() == "true" else 1 - yes for option in row["options"]]
    probabilities = answer["probabilities"]
    keys = [str(i) for i in range(len(ids))] if task == "score" else ids
    if not isinstance(probabilities, dict) or set(probabilities) != set(keys):
        raise ValueError("Response probabilities do not match the expected options")

    values = [_probability(probabilities[key]) for key in keys]
    if not isclose(sum(values), 1, abs_tol=0.001):
        raise ValueError("Categorical probabilities must sum to 1")
    return values


def _probability(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected a probability between 0 and 1")
    return float(value)
