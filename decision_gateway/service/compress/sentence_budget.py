"""Select scored text spans under a shared token budget."""

from collections.abc import Callable


def select_sentences(
    candidates: list[tuple[str, float]], budget: int, encode: Callable[[str], list[int]]
) -> str:
    remaining = budget
    selected = []
    for index in sorted(range(len(candidates)), key=lambda i: candidates[i][1], reverse=True):
        separator = "\n" if selected else ""
        cost = len(encode(separator + candidates[index][0]))
        if cost <= remaining:
            selected.append(index)
            remaining -= cost

    while selected:
        result = "\n".join(candidates[index][0] for index in sorted(selected))
        if len(encode(result)) <= budget:
            return result
        selected.pop()
    return ""
