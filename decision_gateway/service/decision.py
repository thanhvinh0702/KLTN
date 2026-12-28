"""Select the provider from the model name, compress state, and forward the request."""

from asyncio import Task, create_task, shield, to_thread
from collections.abc import Callable
from logging import getLogger
from time import perf_counter

from ..config.openrouter import OPENROUTER_ENDPOINT, openrouter_model_id
from ..models.decision_result import DecisionResult
from ..models.request_metrics import DecisionRequestMetrics
from ..models.settings import Settings
from ..repository.upstream import UpstreamRepository
from .compress import CompressionInputError, StateCompressor
from .console import ConsoleService

logger = getLogger(__name__)


class InvalidDecisionRequest(ValueError):
    """The payload does not have the required decision request structure."""


class UnknownModel(ValueError):
    """The requested model name has no supported provider."""


class CompressionUnavailable(Exception):
    """The selected compressor could not be loaded."""


class DecisionService:
    def __init__(
        self,
        settings: Settings,
        repository: UpstreamRepository,
        compressor_factories: dict[str, Callable[[], StateCompressor]],
        console: ConsoleService,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._compressor_factories = compressor_factories
        self._console = console
        self._compressors: dict[str, Task[StateCompressor]] = {}

    async def _get_compressor(self, strategy: str) -> StateCompressor:
        task = self._compressors.get(strategy)
        if task is None:
            task = create_task(to_thread(self._compressor_factories[strategy]))
            self._compressors[strategy] = task
        try:
            return await shield(task)
        except Exception as exc:
            if self._compressors.get(strategy) is task:
                del self._compressors[strategy]
                logger.exception("Could not initialize compressor %s", strategy)
            raise CompressionUnavailable(f"Could not load compression strategy: {strategy}") from exc

    async def decide(self, payload: dict, *, metrics: DecisionRequestMetrics | None = None) -> DecisionResult:
        if metrics is None:
            metrics = DecisionRequestMetrics()
        if "state" not in payload:
            raise InvalidDecisionRequest("state is required")
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise InvalidDecisionRequest("questions must be a nonempty object")

        upstream_payload = payload.copy()
        if "model_name" in upstream_payload:
            model = upstream_payload.pop("model_name")
            if upstream_payload.pop("model", model) != model:
                raise InvalidDecisionRequest("model and model_name must match when both are provided")
        else:
            model = upstream_payload.pop("model", None)
        if not isinstance(model, str) or not model.strip():
            raise InvalidDecisionRequest("model_name must be a nonempty string")
        model_id = openrouter_model_id(model)
        if model_id is None:
            raise UnknownModel("Expected a model name in the form openrouter/<author>/<model>.")
        upstream_payload["model"] = model_id
        metrics.model = model

        compress = upstream_payload.pop("compress", False)
        ratio = upstream_payload.pop("compression_ratio", None)
        strategy = upstream_payload.pop("compression_strategy", self._settings.compression_strategy)
        api_key = await self._console.openrouter_api_key()
        state = upstream_payload["state"]
        metrics.state_chars_before = len(state) if isinstance(state, str) else None
        if not isinstance(compress, bool):
            raise InvalidDecisionRequest("compress must be a boolean")
        if compress:
            if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
                raise InvalidDecisionRequest("compression_ratio must be a number between 0 and 1")
            if not isinstance(state, str):
                raise InvalidDecisionRequest("state must be a string when compression is enabled")
            if not isinstance(strategy, str) or strategy not in self._compressor_factories:
                strategies = ", ".join(self._compressor_factories)
                raise InvalidDecisionRequest(f"compression_strategy must be one of: {strategies}")
            metrics.compression_strategy = strategy
            metrics.compression_ratio = ratio
            started = perf_counter()
            try:
                compressor = await self._get_compressor(strategy)
                upstream_payload["state"] = await to_thread(
                    compressor.compress, state, ratio, questions=questions
                )
            except CompressionInputError as exc:
                raise InvalidDecisionRequest(str(exc)) from exc
            finally:
                metrics.compression_ms = round((perf_counter() - started) * 1000, 1)

        forwarded_state = upstream_payload["state"]
        metrics.state_chars_after = len(forwarded_state) if isinstance(forwarded_state, str) else None
        started = perf_counter()
        try:
            response = await self._repository.forward(OPENROUTER_ENDPOINT, upstream_payload, api_key=api_key)
        finally:
            metrics.upstream_ms = round((perf_counter() - started) * 1000, 1)
        return DecisionResult(upstream=response, prompt_before=state, prompt_after=forwarded_state)
