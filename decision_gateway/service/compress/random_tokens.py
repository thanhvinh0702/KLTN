"""Drop randomly selected token positions from a text state."""

from random import sample

import tiktoken


class RandomTokenCompressor:
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding_name = encoding_name

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 0 or not state:
            return state
        if ratio == 1:
            return ""

        encoding = tiktoken.get_encoding(self._encoding_name)
        tokens = encoding.encode_ordinary(state)
        remove_count = int(len(tokens) * ratio)
        if remove_count == 0:
            return state

        removed = set(sample(range(len(tokens)), remove_count))
        retained = [token for index, token in enumerate(tokens) if index not in removed]
        # Token deletion can leave incomplete UTF-8 characters at token boundaries.
        return encoding.decode(retained, errors="ignore")
