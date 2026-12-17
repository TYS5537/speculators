"""Capture the last generated token's hidden state with synchronous vLLM 0.27.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.outputs import DraftTokenIds
    from vllm.v1.request import Request


def _enabled(request: Request) -> bool:
    params = request.kv_transfer_params or {}
    if (
        params.get("include_output_tokens") is not True
        or params.get("speculators_complete_hs") is not True
    ):
        return False
    # Deferring an output by one step would misalign logprobs or grammar
    # updates. String stops are detected in the frontend, outside the scheduler.
    sampling = request.sampling_params
    return (
        sampling is not None
        and not sampling.stop
        and sampling.num_logprobs is None
        and sampling.prompt_logprobs is None
        and request.structured_output_request is None
        and not request.resumable
    )


class FinalTokenScheduler(Scheduler):
    """Opt-in extra forward pass for extract_hidden_states generation requests."""

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        if vllm_config.scheduler_config.async_scheduling:
            raise ValueError("FinalTokenScheduler requires --no-async-scheduling")
        super().__init__(vllm_config, *args, **kwargs)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        super().update_draft_token_ids(draft_token_ids)
        # extract_hidden_states returns the sampled token as a dummy draft.
        # Keep the worker's HS write and use target-only sampling throughout.
        for req_id in draft_token_ids.req_ids:
            request = self.requests.get(req_id)
            if request is not None and _enabled(request):
                request.spec_token_ids = []

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        if (
            is_stale or not new_token_ids or request.status != RequestStatus.RUNNING
        ) and _enabled(request):
            return [], False
        pending = getattr(request, "speculators_pending_stop", None)
        if pending is not None:
            request.status, request.stop_reason, token = pending
            del request.speculators_pending_stop
            if request.num_computed_tokens >= request.num_tokens:
                request.speculators_discard = new_token_ids[0]
            return [token], True

        # vLLM appends the real tokens, checks all stopping criteria, and trims
        # the sampled list in place. Never change the requested sampling limits.
        last_sample = new_token_ids[-1] if new_token_ids else None
        tokens, stopped = super()._update_request_with_output(
            request, new_token_ids, is_stale=is_stale
        )
        if not stopped or not _enabled(request):
            return tokens, stopped
        if request.num_computed_tokens >= request.num_tokens:
            # A stop inside an accepted multi-token block already has its HS.
            # Waiting for a decode here would stall with zero tokens to schedule.
            request.speculators_discard = last_sample
            return tokens, True
        if (
            request.num_tokens >= self.max_model_len
            or request.num_computed_tokens != request.num_tokens - 1
        ):
            # No safe extra slot. The client validates the file and can replay.
            return tokens, True

        # Keep the stop token in the model input. Deliver it to the detokenizer
        # together with its original finish metadata on the next step. State
        # follows the request across preemption and disappears on cancellation.
        request.speculators_pending_stop = (
            request.status,
            request.stop_reason,
            tokens[-1],
        )
        request.status = RequestStatus.RUNNING
        request.stop_reason = None
        return tokens[:-1], False

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        discard = getattr(request, "speculators_discard", None)
        if discard is None:
            return super()._connector_finished(request)
        # ExampleHiddenStatesConnector copies all_token_ids[:-1]. Expose the
        # extra sample only for this callback, never in the actual output IDs.
        original = request.all_token_ids
        request.all_token_ids = [*original, discard]
        try:
            return super()._connector_finished(request)
        finally:
            request.all_token_ids = original
            del request.speculators_discard
