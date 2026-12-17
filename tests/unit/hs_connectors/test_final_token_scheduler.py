"""Exercise the vLLM scheduler hooks without a GPU or a vLLM installation."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Request:
    def __init__(self, max_tokens=8):
        self.kv_transfer_params = {
            "include_output_tokens": True,
            "speculators_complete_hs": True,
        }
        self.sampling_params = SimpleNamespace(
            stop=[], num_logprobs=None, prompt_logprobs=None
        )
        self.resumable = False
        self.structured_output_request = None
        self.status = "running"
        self.stop_reason = None
        self.spec_token_ids = []
        self.all_token_ids = [11, 12]
        self.num_computed_tokens = 2
        self.max_tokens = max_tokens

    @property
    def num_tokens(self):
        return len(self.all_token_ids)


class _Scheduler:
    """Subset of the synchronous vLLM 0.27.1 scheduler and connector."""

    def __init__(self, vllm_config):
        self.requests = {}
        self.max_model_len = 32
        self.fail_write = False

    def update_draft_token_ids(self, drafts):
        for req_id, tokens in zip(drafts.req_ids, drafts.draft_token_ids, strict=True):
            if req_id in self.requests:
                self.requests[req_id].spec_token_ids = tokens

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        for i, token in enumerate(new_token_ids):
            request.all_token_ids.append(token)
            if token in (0, 7):
                request.status = "stop"
                request.stop_reason = token or None
            elif request.num_tokens >= min(self.max_model_len, 2 + request.max_tokens):
                request.status = "length"
            else:
                continue
            del new_token_ids[i + 1 :]
            return new_token_ids, True
        return new_token_ids, False

    def _connector_finished(self, request):
        if self.fail_write:
            raise RuntimeError("connector failed")
        return True, {"saved": list(request.all_token_ids)[:-1]}


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.sched.scheduler",
        SimpleNamespace(Scheduler=_Scheduler),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.request",
        SimpleNamespace(RequestStatus=SimpleNamespace(RUNNING="running")),
    )
    path = (
        Path(__file__).resolve().parents[3]
        / "hs_connectors/src/hs_connectors/final_token_scheduler.py"
    )
    spec = importlib.util.spec_from_file_location("test_final_token_impl", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=False))
    return module.FinalTokenScheduler(config)


def test_requires_sync_scheduler(scheduler):
    config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=True))
    with pytest.raises(ValueError, match="--no-async-scheduling"):
        type(scheduler)(config)


@pytest.mark.parametrize(
    ("last", "status", "reason"),
    [(0, "stop", None), (7, "stop", 7), (2, "length", None)],
)
def test_only_real_tokens_reach_frontend_and_connector(scheduler, last, status, reason):
    req = _Request(max_tokens=2)
    step = scheduler._update_request_with_output
    assert step(req, [4]) == ([4], False)
    req.num_computed_tokens += 1
    assert step(req, [last]) == ([], False)
    assert req.status == "running"
    assert req.stop_reason is None
    assert req.num_tokens - req.num_computed_tokens == 1
    req.num_computed_tokens += 1
    assert step(req, [99]) == ([last], True)
    assert (req.status, req.stop_reason) == (status, reason)
    assert req.max_tokens == 2
    expected = [11, 12, 4, last]
    assert scheduler._connector_finished(req) == (True, {"saved": expected})
    assert req.all_token_ids == expected


def test_dummy_drafts_removed_only_for_opted_in_requests(scheduler):
    opted, ordinary = _Request(), _Request()
    ordinary.kv_transfer_params = None
    scheduler.requests = {"a": opted, "b": ordinary}
    drafts = SimpleNamespace(
        req_ids=["a", "b", "gone"], draft_token_ids=[[5], [6], [7]]
    )
    scheduler.update_draft_token_ids(drafts)
    assert opted.spec_token_ids == []
    assert scheduler._update_request_with_output(opted, [7]) == ([], False)
    scheduler.update_draft_token_ids(drafts)
    assert opted.spec_token_ids == []
    assert ordinary.spec_token_ids == [6]


@pytest.mark.parametrize(
    "params", [None, {"include_output_tokens": True}, {"speculators_complete_hs": True}]
)
def test_default_behavior_unchanged(scheduler, params):
    req = _Request()
    req.kv_transfer_params = params
    assert scheduler._update_request_with_output(req, [7]) == ([7], True)
    assert req.status == "stop"
    assert req.stop_reason == 7


@pytest.mark.parametrize("field", ["num_logprobs", "prompt_logprobs", "stop"])
def test_frontend_sensitive_options_use_standard_scheduler(scheduler, field):
    req = _Request()
    setattr(req.sampling_params, field, ["end"] if field == "stop" else 0)
    assert scheduler._update_request_with_output(req, [0]) == ([0], True)


def test_context_limit_does_not_schedule_an_impossible_step(scheduler):
    scheduler.max_model_len = 3
    req = _Request()
    assert scheduler._update_request_with_output(req, [4]) == ([4], True)
    assert req.status == "length"
    assert scheduler._connector_finished(req)[1]["saved"] == [11, 12]


def test_missing_computation_cannot_claim_the_last_row(scheduler):
    req = _Request()
    assert scheduler._update_request_with_output(req, [0]) == ([], False)
    assert scheduler._update_request_with_output(req, [5]) == ([0], True)
    assert scheduler._connector_finished(req)[1]["saved"] == [11, 12]


def test_early_stop_in_verified_block_needs_no_extra_step(scheduler):
    req = _Request()
    req.num_computed_tokens = 3
    assert scheduler._update_request_with_output(req, [7, 6]) == ([7], True)
    assert scheduler._connector_finished(req)[1]["saved"] == [11, 12, 7]
    assert req.all_token_ids == [11, 12, 7]


def test_last_token_of_block_pending_across_preemption(scheduler):
    req = _Request()
    req.num_computed_tokens = 3
    step = scheduler._update_request_with_output
    assert step(req, [4, 7]) == ([4], False)
    req.status = "preempted"
    req.num_computed_tokens = 0
    assert step(req, [99], is_stale=True) == ([], False)
    req.status = "running"
    assert step(req, []) == ([], False)
    req.num_computed_tokens = 4
    assert step(req, [6]) == ([7], True)
    assert scheduler._connector_finished(req)[1]["saved"] == [11, 12, 4, 7]


def test_abort_cannot_finish_another_request_with_reused_id(scheduler):
    req = _Request()
    scheduler.requests["a"] = req
    assert scheduler._update_request_with_output(req, [0]) == ([], False)
    req.status = "aborted"
    assert scheduler._update_request_with_output(req, [6]) == ([], False)
    scheduler.requests["a"] = _Request()
    assert scheduler._update_request_with_output(scheduler.requests["a"], [5]) == (
        [5],
        False,
    )


def test_connector_exception_restores_original_tokens(scheduler):
    req = _Request()
    original = req.all_token_ids
    assert scheduler._update_request_with_output(req, [0]) == ([], False)
    req.num_computed_tokens += 1
    assert scheduler._update_request_with_output(req, [6]) == ([0], True)
    scheduler.fail_write = True
    with pytest.raises(RuntimeError, match="connector failed"):
        scheduler._connector_finished(req)
    assert req.all_token_ids is original
    assert original == [11, 12, 0]
