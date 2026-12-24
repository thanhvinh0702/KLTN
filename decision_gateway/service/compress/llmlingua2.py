"""Compress text state with the LLMLingua-2 token classifier."""

class LLMLingua2Compressor:
    def __init__(self, device: str = "cpu", batch_size: int = 50) -> None:
        from llmlingua import PromptCompressor

        self._compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
            use_llmlingua2=True,
            device_map=device,
            llmlingua2_config={"max_batch_size": batch_size},
        )

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 1:
            return ""
        if ratio == 0 or not state.strip():
            return state

        # The gateway specifies the fraction to remove. LLMLingua expects the fraction to keep.
        result = self._compressor.compress_prompt(state, rate=1 - ratio)
        return result["compressed_prompt"]
