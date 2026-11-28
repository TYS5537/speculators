"""CPU adapter tests: mock transport, real tensors and existing acceptance math."""

import importlib.util
import json
import math
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import openai
import pytest
import torch
from safetensors.torch import save_file

from speculators_dsv4 import HS_FORMAT, contract
from speculators_dsv4 import offline as backend
from speculators_dsv4.contract import MANIFEST, make_manifest
from speculators_dsv4.hs_http_server import HiddenStatesServer
from speculators_eval.diagnostics import capture_sample_failure

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("mode", ["reference", "block", "greedy"])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("model_name", [None, "served-target"])
def test_real_http_transport_preserves_reference_and_block_tensors(
    target_fixture, tmp_path, mode, keep, model_name
):
    report = target_fixture.report
    layers = target_fixture.draft.target_layer_ids
    remote, local = tmp_path / "http-server", tmp_path / "downloads"
    remote.mkdir()
    remote_report = {**report, "model_path": "/server-only/models/dsv4"}
    (remote / MANIFEST).write_text(json.dumps(make_manifest(remote_report, layers)))
    served_name = model_name or remote_report["model_path"]
    training_cache = remote / "hs_0.safetensors"
    training_cache.write_bytes(b"training cache must survive")
    token = "fixture-secret-0123456789abcdef0123456789"
    server = HiddenStatesServer(("127.0.0.1", 0), remote, token)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    paths = []

    def create(**kwargs):
        assert kwargs["model"] == served_name
        prefix = kwargs["prompt"]
        request_id = kwargs["extra_body"]["request_id"]
        assert request_id.startswith("hshttp-")
        path = remote / f"cmpl-{request_id}-0.safetensors"
        paths.append(path)
        if mode != "reference":
            block = kwargs["extra_body"]["kv_transfer_params"]["dsv4_block_verify"]
            start, hidden_start = block["logits_start"], block["hidden_start"]
            packet = {
                "token_ids": torch.tensor(prefix, dtype=torch.int64),
                "verification_metadata": torch.tensor(
                    [block["version"], len(prefix), start, hidden_start]
                ),
                "layer_ids": torch.tensor([*layers, 43]),
                "logprobs": torch.stack(
                    [
                        _native_logprobs(prefix[: i + 1])
                        for i in range(start, len(prefix))
                    ]
                ),
                "hidden_states": _hidden_for(prefix)[hidden_start:].contiguous(),
            }
            if block.get("output_mode") == "greedy":
                packet["greedy_token_ids"] = packet.pop("logprobs").argmax(-1)
            if block.get("profile"):
                packet["server_timings"] = torch.tensor(
                    [0.1, 0.02, 0.01], dtype=torch.float64
                )
            transfer = {
                "hidden_states_path": str(path),
                "dsv4_block_verify_version": block["version"],
            }
            choice = SimpleNamespace(prompt_token_ids=prefix)
        else:
            packet = {
                "token_ids": torch.tensor(prefix),
                "hidden_states": _hidden_for(prefix).contiguous(),
            }
            transfer = {"hidden_states_path": str(path)}
            top = {
                f"token_id:{i}": value
                for i, value in enumerate(_native_logprobs(prefix).tolist())
            }
            choice = SimpleNamespace(
                prompt_token_ids=prefix, logprobs=SimpleNamespace(top_logprobs=[top])
            )
        save_file(packet, str(path))
        return SimpleNamespace(
            id=f"cmpl-{request_id}",
            model=served_name,
            choices=[choice],
            kv_transfer_params=transfer,
        )

    try:
        target = backend.DSV4OfflineTarget.from_contract(
            report,
            layers,
            hidden_states_path=local,
            client=SimpleNamespace(completions=SimpleNamespace(create=create)),
            model_name=model_name,
            max_model_len=64,
            hs_http_endpoint=f"http://127.0.0.1:{server.server_port}",
            hs_http_token=token,
            verification_mode="block" if mode == "greedy" else mode,
            keep_hidden_states=keep,
            profile=mode == "greedy",
        )
        if mode == "greedy":
            target.configure_evaluation(
                temperature=0.0, requires_target_logits=False, block_output="auto"
            )
        assert target.model_name == served_name
        cache = target.new_cache()
        for tokens in ([2, 0], [1, 3, 4], [0, 2]):
            start = len(cache.tokens)
            output = _forward(target, cache, tokens)
            logits_start = start if start else len(tokens) - 1
            expected = torch.stack(
                [
                    _native_logprobs(cache.tokens[: i + 1])
                    for i in range(logits_start, len(cache.tokens))
                ]
            ).unsqueeze(0)
            if mode == "greedy":
                assert output.logits is None
                assert torch.equal(output.greedy_token_ids, expected.argmax(-1))
            else:
                torch.testing.assert_close(output.logits, expected)
            for slot, layer in enumerate(layers):
                torch.testing.assert_close(
                    output.hidden_states[layer],
                    _hidden_for(cache.tokens)[start:, slot].unsqueeze(0),
                )
            if tokens == [1, 3, 4]:
                cache.crop(4)
        assert all(path.exists() is keep for path in paths)
        assert training_cache.read_bytes() == b"training cache must survive"
        assert list(local.iterdir()) == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _load_evaluator():
    path = ROOT / "scripts/evaluate/dspark_offline_eval.py"
    spec = importlib.util.spec_from_file_location("dsv4_offline_eval_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.torch = torch
    return module


def test_eval_run_binds_local_verifier_before_loading_weights(
    target_fixture, tmp_path, monkeypatch
):
    evaluator = _load_evaluator()
    report = target_fixture.report
    training_path = "/training-host/models/dsv4"
    layers = target_fixture.draft.target_layer_ids
    saved_contract = {
        **make_manifest({**report, "model_path": training_path}, layers),
        "runtime_quantization": {"method": None},
    }
    saved = {
        "target_hidden_state_format": HS_FORMAT,
        "aux_hidden_state_layer_ids": layers,
        "target_training_contract": saved_contract,
        "speculators_config": {"verifier": {"name_or_path": training_path}},
    }
    config = SimpleNamespace(
        to_dict=lambda: saved,
        speculators_config=SimpleNamespace(
            verifier=SimpleNamespace(name_or_path=training_path)
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--target-backend",
            "dsv4-vllm",
            "--verifier-model",
            report["model_path"],
            "--draft-model",
            str(tmp_path / "draft"),
            "--datasets-root",
            str(tmp_path / "dataset"),
            "--output-dir",
            str(tmp_path / "output"),
            "--hidden-states-path",
            str(tmp_path / "hs"),
            "--vllm-endpoint",
            "http://target.fixture/v1",
            "--device",
            "cpu",
            "--dtype",
            "bfloat16",
        ],
    )
    args = evaluator.parse_args()
    monkeypatch.setattr(
        evaluator, "_validate_target_cache_support", lambda *args: report["config"]
    )
    monkeypatch.setattr(contract, "inspect_checkpoint", lambda *args: report)
    monkeypatch.setattr(evaluator, "_load_draft_config", lambda *args: config)
    monkeypatch.setattr(
        evaluator, "_load_vocab_mapping_tensors", lambda **kwargs: (None, None)
    )
    monkeypatch.setattr(evaluator, "_resolve_draft_attn_impl", lambda *args: None)

    def load(_path, **kwargs):
        assert (
            kwargs["config"].speculators_config.verifier.name_or_path
            == report["model_path"]
        )
        assert saved["speculators_config"]["verifier"]["name_or_path"] == training_path
        assert saved_contract["model_path"] == training_path
        raise RuntimeError("test stopped before loading real weights")

    model_module = ModuleType("speculators.model")
    model_module.SpeculatorModel = SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules, "speculators.model", model_module)
    with ExitStack() as resources, pytest.raises(RuntimeError, match="test stopped"):
        evaluator._run(args, resources)


class TinyDraft(torch.nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.target_layer_ids = [1, 11]
        self.config = SimpleNamespace(
            target_hidden_state_format=HS_FORMAT,
            speculators_config=SimpleNamespace(
                verifier=SimpleNamespace(name_or_path=str(model_path)),
            ),
        )


def _hidden_for(tokens):
    """Each position/layer has a different exact BF16 integer for slicing checks."""
    positions = torch.arange(len(tokens), dtype=torch.float32).view(-1, 1, 1)
    slots = torch.arange(3, dtype=torch.float32).view(1, -1, 1)
    return (positions * 10 + slots).expand(-1, -1, 4).to(torch.bfloat16)


@pytest.fixture
def target_fixture(tmp_path, monkeypatch):
    model_path = tmp_path / "target"
    model_path.mkdir()
    report = {
        "model_path": str(model_path),
        "checkpoint_signature": "test-checkpoint",
        "config": {
            "model_type": "deepseek_v4",
            "hidden_size": 4,
            "num_hidden_layers": 43,
            "vocab_size": 5,
            "eos_token_id": 4,
        },
    }
    monkeypatch.setattr(backend, "read_eval_manifest", lambda _path, expected: expected)
    draft = TinyDraft(model_path)
    target = backend.DSV4OfflineTarget(
        draft_model=draft,
        report=report,
        hidden_states_path=tmp_path / "hs",
        client=object(),
        model_name="served-target",
        max_model_len=64,
    )
    requests = []
    logprobs = [math.log(value) for value in [0.05, 0.1, 0.15, 0.3, 0.4]]

    def request(prefix, need_hidden):
        requests.append((list(prefix), need_hidden))
        return logprobs, _hidden_for(prefix) if need_hidden else None

    monkeypatch.setattr(target, "_request", request)
    return SimpleNamespace(
        target=target,
        draft=draft,
        requests=requests,
        logprobs=logprobs,
        request=request,
        report=report,
    )


def _forward(target, cache, tokens, *, hidden=True):
    start = cache.get_seq_length()
    return target(
        input_ids=torch.tensor([tokens], dtype=torch.long),
        position_ids=torch.arange(start, start + len(tokens)).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=hidden,
    )


def test_prefill_requests_only_last_distribution_but_keeps_all_prompt_hs(
    target_fixture,
):
    target = target_fixture.target
    cache = target.new_cache()
    output = _forward(target, cache, [2, 0, 3])

    assert target_fixture.requests == [([2, 0, 3], True)]
    assert cache.tokens == [2, 0, 3]
    assert output.logits.shape == (1, 1, 5)
    torch.testing.assert_close(
        output.logits.float(),
        torch.tensor(target_fixture.logprobs).view(1, 1, 5),
    )
    for slot, layer in enumerate(target_fixture.draft.target_layer_ids):
        torch.testing.assert_close(
            output.hidden_states[layer], _hidden_for([2, 0, 3])[:, slot].unsqueeze(0)
        )


def test_verify_requests_every_prefix_and_returns_only_new_suffix(target_fixture):
    target = target_fixture.target
    cache = target.new_cache()
    _forward(target, cache, [2, 0])
    target_fixture.requests.clear()

    output = _forward(target, cache, [1, 3, 4])

    assert target_fixture.requests == [
        ([2, 0, 1], False),
        ([2, 0, 1, 3], False),
        ([2, 0, 1, 3, 4], True),
    ]
    assert cache.tokens == [2, 0, 1, 3, 4]
    assert output.logits.shape == (1, 3, 5)
    full_hidden = _hidden_for(cache.tokens)
    for slot, layer in enumerate(target_fixture.draft.target_layer_ids):
        assert output.hidden_states[layer].shape == (1, 3, 4)
        torch.testing.assert_close(
            output.hidden_states[layer], full_hidden[2:, slot].unsqueeze(0)
        )


def test_crop_excludes_rejected_tokens_from_next_remote_prefix(target_fixture):
    target = target_fixture.target
    cache = target.new_cache()
    _forward(target, cache, [2, 0])
    _forward(target, cache, [1, 3, 4])
    # Anchor 1 and candidate 3 accepted; candidate 4 rejected, next anchor is 0.
    cache.crop(4)
    target_fixture.requests.clear()

    output = _forward(target, cache, [0, 2])

    assert target_fixture.requests == [
        ([2, 0, 1, 3, 0], False),
        ([2, 0, 1, 3, 0, 2], True),
    ]
    assert cache.tokens == [2, 0, 1, 3, 0, 2]
    torch.testing.assert_close(
        output.hidden_states[1], _hidden_for(cache.tokens)[4:, 0].unsqueeze(0)
    )


def test_position_mismatch_fails_before_request_and_does_not_mutate_cache(
    target_fixture,
):
    target = target_fixture.target
    cache = target.new_cache()
    _forward(target, cache, [2, 0])
    target_fixture.requests.clear()

    with pytest.raises(ValueError):
        target(
            input_ids=torch.tensor([[1, 3]]),
            position_ids=torch.tensor([[1, 2]]),
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )
    assert target_fixture.requests == []
    assert cache.tokens == [2, 0]


def test_new_target_cache_uses_backend_factory_and_preserves_hf_fallback():
    evaluator = _load_evaluator()
    service_cache = object()
    hf_cache = object()
    evaluator.DynamicCache = lambda: hf_cache

    assert (
        evaluator._new_target_cache(SimpleNamespace(new_cache=lambda: service_cache))
        is service_cache
    )
    assert evaluator._new_target_cache(object()) is hf_cache


def test_ascend_worker_command_preserves_remote_target_configuration(
    tmp_path, monkeypatch
):
    evaluator = _load_evaluator()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dspark_offline_eval.py",
            "--verifier-model",
            str(tmp_path / "target"),
            "--draft-model",
            str(tmp_path / "draft"),
            "--datasets-root",
            str(tmp_path / "datasets"),
            "--target-backend",
            "dsv4-vllm",
            "--vllm-endpoint",
            "http://target-host:8001/v1",
            "--hidden-states-path",
            str(tmp_path / "hs"),
            "--served-model-name",
            "served-target",
            "--dsv4-max-model-len",
            "8192",
            "--dsv4-verification-mode",
            "block",
            "--dsv4-kv-reuse",
            "--target-request-timeout",
            "321",
            "--keep-target-hs",
        ],
    )
    args = evaluator.parse_args()
    command = evaluator._worker_command(
        args,
        dataset_path=tmp_path / "datasets/sample.jsonl",
        shard_index=2,
        num_shards=4,
        output_dir=tmp_path / "output",
    )
    expected = {
        "--target-backend": "dsv4-vllm",
        "--vllm-endpoint": "http://target-host:8001/v1",
        "--hidden-states-path": str(tmp_path / "hs"),
        "--served-model-name": "served-target",
        "--dsv4-max-model-len": "8192",
        "--dsv4-verification-mode": "block",
        "--target-request-timeout": "321.0",
        "--worker-shard-index": "2",
        "--worker-num-shards": "4",
    }
    for flag, value in expected.items():
        assert command[command.index(flag) + 1] == value
    assert "--keep-target-hs" in command
    assert "--dsv4-kv-reuse" in command
    assert "--measure-base-speedup" not in command


def test_service_logprobs_preserve_temperature_distribution_and_greedy():
    evaluator = _load_evaluator()
    logits = torch.tensor([[[1.0, 2.0, -1.0, 0.0]]])
    server_logprobs = logits.log_softmax(-1)

    for temperature in (0.0, 0.5, 1.0, 1.7):
        torch.testing.assert_close(
            evaluator.logits_to_probs(server_logprobs, temperature),
            evaluator.logits_to_probs(logits, temperature),
        )


def test_greedy_verify_accepts_matching_prefix_and_rejects_first_mismatch(
    target_fixture, monkeypatch
):
    evaluator = _load_evaluator()
    target = target_fixture.target
    probabilities = [0.1, 0.6, 0.1, 0.1, 0.1]

    def request(prefix, need_hidden):
        return (
            [math.log(value) for value in probabilities],
            _hidden_for(prefix) if need_hidden else None,
        )

    monkeypatch.setattr(target, "_request", request)
    cache = target.new_cache()
    _forward(target, cache, [3, 0])
    proposal = evaluator.DraftProposal(
        draft_token_count=2,
        verify_input_ids=torch.tensor([[2, 1, 4]]),
        draft_probs=torch.nn.functional.one_hot(
            torch.tensor([[1, 4]]), num_classes=5
        ).float(),
    )
    verification = evaluator.verify_draft_tokens(
        target_model=target,
        proposal=proposal,
        position_ids=torch.arange(8).unsqueeze(0),
        start=2,
        past_key_values_target=cache,
        temperature=0.0,
        max_proposal_tokens=2,
        current_token_ids=torch.tensor([[2]]),
    )

    assert verification.accepted_draft_tokens == 1
    assert verification.next_token.item() == 1
    assert verification.accept_probs.tolist() == [[1.0, 0.0]]
    cache.crop(4)
    assert cache.tokens == [3, 0, 2, 1]


def test_temperature_one_uses_probability_ratio_and_residual_distribution(
    target_fixture, monkeypatch
):
    evaluator = _load_evaluator()
    target = target_fixture.target
    probabilities = [0.1, 0.2, 0.4, 0.2, 0.1]
    draft_probs = torch.tensor([[[0.2, 0.4, 0.2, 0.1, 0.1]]])

    def request(prefix, need_hidden):
        return (
            [math.log(value) for value in probabilities],
            _hidden_for(prefix) if need_hidden else None,
        )

    monkeypatch.setattr(target, "_request", request)
    monkeypatch.setattr(torch, "rand_like", lambda values: torch.full_like(values, 0.9))
    residuals = []

    def choose_highest(probs):
        residuals.append(probs.clone())
        return probs.argmax(dim=-1)

    monkeypatch.setattr(evaluator, "sample_from_probs", choose_highest)
    cache = target.new_cache()
    _forward(target, cache, [3, 0])
    verification = evaluator.verify_draft_tokens(
        target_model=target,
        proposal=evaluator.DraftProposal(
            draft_token_count=1,
            verify_input_ids=torch.tensor([[2, 1]]),
            draft_probs=draft_probs,
        ),
        position_ids=torch.arange(6).unsqueeze(0),
        start=2,
        past_key_values_target=cache,
        temperature=1.0,
        max_proposal_tokens=1,
        current_token_ids=torch.tensor([[2]]),
    )

    assert verification.accepted_draft_tokens == 0
    assert verification.accept_probs.item() == pytest.approx(0.5)
    assert verification.support_accept_rates.item() == pytest.approx(0.7)
    assert verification.next_token.item() == 2
    torch.testing.assert_close(
        residuals[0],
        torch.tensor([[0.0, 0.0, 2 / 3, 1 / 3, 0.0]]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_decoding_loop_keeps_anchor_out_of_context_until_verification(
    target_fixture, monkeypatch
):
    evaluator = _load_evaluator()
    target = target_fixture.target
    target.max_model_len = 5  # Prompt + output fits without a full extra draft block.
    cache = target.new_cache()
    monkeypatch.setattr(target, "new_cache", lambda: cache)
    contexts = []

    def init_context(*, initial_output, initial_token):
        assert initial_token.tolist() == [[4]]
        context = SimpleNamespace(hidden=initial_output.hidden_states[1])
        contexts.append(context)
        return context

    def propose(*, context, output_ids, position_ids, start, stop_token_ids):
        assert start == 2
        assert context.hidden.shape == (1, start, 4)
        assert cache.get_seq_length() == start
        assert output_ids[:, start].item() == 4
        return evaluator.DraftProposal(
            draft_token_count=2,
            verify_input_ids=torch.tensor([[4, 4, 4]]),
            draft_probs=torch.nn.functional.one_hot(
                torch.tensor([[4, 4]]), num_classes=5
            ).float(),
        )

    def update(context, verification):
        pytest.fail("The final verification must not prepare another draft round")

    result = evaluator.generate_decoding_sample(
        target_model=target,
        input_ids=torch.tensor([[2, 0]]),
        max_new_tokens=3,
        max_proposal_tokens=2,
        temperature=0.0,
        stop_token_ids=None,
        init_context=init_context,
        propose=propose,
        update=update,
    )

    assert result.output_ids.tolist() == [[2, 0, 4, 4, 4]]
    assert result.num_output_tokens == 3
    assert result.proposal_lengths == [1]
    assert result.accepted_draft_lengths == [1]
    assert result.accept_prob_lists == [[1.0]]
    assert target_fixture.requests == [
        ([2, 0], True),
        ([2, 0, 4], False),
        ([2, 0, 4, 4], True),
    ]
    assert cache.tokens == [2, 0, 4, 4]
    assert contexts[0].hidden.shape == (1, 2, 4)


def test_request_failure_does_not_commit_candidate_tokens(target_fixture, monkeypatch):
    target = target_fixture.target
    cache = target.new_cache()
    _forward(target, cache, [2, 0])

    def request(prefix, need_hidden):
        raise RuntimeError("simulated transport failure")

    monkeypatch.setattr(target, "_request", request)
    with pytest.raises(RuntimeError, match="simulated transport failure"):
        _forward(target, cache, [1, 3])
    assert cache.tokens == [2, 0]


@pytest.mark.parametrize("max_proposal_tokens", [0, 3, 128])
@pytest.mark.parametrize(("prompt_length", "max_new_tokens"), [(60, 4), (63, 1)])
def test_context_budget_allows_exact_output_limit(
    target_fixture, prompt_length, max_new_tokens, max_proposal_tokens
):
    target = target_fixture.target
    target.validate_request_budget(prompt_length, max_new_tokens, max_proposal_tokens)


def test_context_budget_rejects_one_token_over_output_limit(target_fixture):
    target = target_fixture.target
    with pytest.raises(ValueError, match="65 target positions"):
        target.validate_request_budget(61, 4, 3)


@pytest.mark.parametrize("max_new_tokens", [0, -1])
def test_context_budget_rejects_nonpositive_generation_length(
    target_fixture, max_new_tokens
):
    with pytest.raises(ValueError, match="max_new_tokens must be > 0"):
        target_fixture.target.validate_request_budget(4, max_new_tokens, 3)


@pytest.fixture
def request_fixture(target_fixture, monkeypatch):
    target = target_fixture.target
    request_id = "0123456789abcdef0123456789abcdef"
    prefix = [2, 0, 3]
    target.hidden_states_path.mkdir()
    path = target.hidden_states_path / f"cmpl-{request_id}-0.safetensors"
    path.touch()
    top = {
        f"token_id:{token}": value
        for token, value in enumerate(target_fixture.logprobs)
    }
    response = SimpleNamespace(
        id=f"cmpl-{request_id}",
        model=target.model_name,
        choices=[
            SimpleNamespace(
                prompt_token_ids=prefix,
                logprobs=SimpleNamespace(top_logprobs=[top]),
            )
        ],
        kv_transfer_params={"hidden_states_path": str(path)},
    )
    calls = []
    reads = []
    deleted = []

    def create(**kwargs):
        calls.append(kwargs)
        return response

    def get_generated(handle):
        reads.append(handle)
        return {"token_ids": torch.tensor(prefix), "hidden_states": _hidden_for(prefix)}

    def delete(handle):
        deleted.append(handle)
        Path(handle).unlink()

    fake_connectors = ModuleType("hs_connectors")
    fake_connectors.FileTransfer = lambda directory: SimpleNamespace(
        get_generated=get_generated, delete=delete
    )
    fake_transfer = ModuleType("hs_connectors.transfer")
    fake_transfer.wait_for_lock = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "hs_connectors", fake_connectors)
    monkeypatch.setitem(sys.modules, "hs_connectors.transfer", fake_transfer)
    monkeypatch.setattr(backend, "uuid4", lambda: SimpleNamespace(hex=request_id))
    target.client = SimpleNamespace(completions=SimpleNamespace(create=create))
    return SimpleNamespace(
        target=target,
        prefix=prefix,
        response=response,
        path=path,
        calls=calls,
        reads=reads,
        deleted=deleted,
        transfer=fake_transfer,
        request_id=request_id,
    )


def test_real_request_uses_full_vocab_neutral_parameters_and_deletes_own_file(
    request_fixture,
):
    case = request_fixture
    probabilities, hidden = backend.DSV4OfflineTarget._request(
        case.target, case.prefix, need_hidden=True
    )

    call = case.calls[0]
    assert call["prompt"] == case.prefix
    assert call["logprobs"] == 5
    assert call["temperature"] == 1.0
    assert call["top_p"] == 1.0
    assert call["max_tokens"] == 1
    assert call["frequency_penalty"] == 0.0
    assert call["presence_penalty"] == 0.0
    assert call["extra_body"]["top_k"] in (-1, 0)
    assert call["extra_body"]["min_p"] == 0.0
    assert call["extra_body"]["repetition_penalty"] == 1.0
    assert call["extra_body"]["return_tokens_as_token_ids"] is True
    assert call["extra_body"]["return_token_ids"] is True
    assert call["extra_body"]["add_special_tokens"] is False
    assert call["extra_body"]["ignore_eos"] is True
    assert case.target.num_target_requests == 1
    assert len(probabilities) == 5
    torch.testing.assert_close(hidden, _hidden_for(case.prefix))
    assert case.reads == [str(case.path)]
    assert case.deleted == [str(case.path)]
    assert not case.path.exists()


def test_intermediate_request_does_not_read_hs_but_cleans_owned_file(request_fixture):
    case = request_fixture
    probabilities, hidden = backend.DSV4OfflineTarget._request(
        case.target, case.prefix, need_hidden=False
    )

    assert len(probabilities) == 5
    assert hidden is None
    assert case.reads == []
    assert case.deleted == [str(case.path)]


def test_request_rejects_truncated_logprobs_and_cleans_owned_file(request_fixture):
    case = request_fixture
    case.response.choices[0].logprobs.top_logprobs = [{"token_id:0": 0.0}]
    with pytest.raises(ValueError, match="full-vocabulary"):
        backend.DSV4OfflineTarget._request(case.target, case.prefix, need_hidden=True)
    assert case.reads == []
    assert case.deleted == [str(case.path)]


def test_mismatched_response_id_cannot_delete_a_file(request_fixture):
    case = request_fixture
    case.response.id = "cmpl-someone-elses-request"
    with pytest.raises(ValueError, match="request ID"):
        backend.DSV4OfflineTarget._request(case.target, case.prefix, need_hidden=True)
    assert case.reads == []
    assert case.deleted == []
    assert case.path.exists()


def test_lock_timeout_leaves_writer_files_intact(request_fixture, monkeypatch):
    case = request_fixture
    lock = Path(str(case.path) + ".lock")
    lock.touch()

    def wait(*args, **kwargs):
        raise TimeoutError("simulated writer timeout")

    monkeypatch.setattr(case.transfer, "wait_for_lock", wait)
    with pytest.raises(TimeoutError, match="simulated writer timeout"):
        backend.DSV4OfflineTarget._request(case.target, case.prefix, need_hidden=True)
    assert case.reads == []
    assert case.deleted == []
    assert case.path.exists()
    assert lock.exists()


def _native_logprobs(prefix):
    # A deterministic causal target with position- and context-sensitive output.
    logits = torch.tensor([0.25, -0.75, 0.5, 0.0, 1.25])
    logits[(sum(prefix) + len(prefix)) % len(logits)] += 1.5
    return logits.log_softmax(-1)


@pytest.fixture
def cached_fixture(block_fixture):
    from speculators_dsv4.cached_target import DSV4CachedTarget  # noqa: PLC0415

    case = block_fixture
    case.target.__class__ = DSV4CachedTarget
    case.snapshots = {}
    case.save_snapshots = True
    case.matched = []

    def snapshot_packet(packet):
        call = case.calls[-1]
        options = call["extra_body"]["kv_transfer_params"]["dsv4_block_verify"]
        assert options["version"] == 3
        cache = options["cache"]
        old = case.snapshots.get(cache["read"], [])
        assert call["prompt"][: len(old)] == old
        assert min(options["logits_start"], options["hidden_start"]) >= len(old)
        case.matched.append(len(old))
        for key in cache["release"]:
            case.snapshots.pop(key, None)
        if case.save_snapshots:
            case.snapshots[cache["write"]] = list(call["prompt"])
        packet["kv_reuse_metadata"] = torch.tensor(
            [len(old), int(case.save_snapshots), 1]
        )

    case.packet_hook = snapshot_packet
    return case


@pytest.mark.parametrize("accepted", [0, 1, 2])
@pytest.mark.parametrize("greedy", [False, True])
def test_cached_target_replays_only_accepted_tail_and_pins_dp(
    cached_fixture, accepted, greedy
):
    case, cache = cached_fixture, cached_fixture.target.new_cache()
    if greedy:
        case.target.configure_evaluation(
            temperature=0.0, requires_target_logits=False, block_output="auto"
        )
    rng = torch.random.get_rng_state()
    _forward(case.target, cache, [2, 0])
    _forward(case.target, cache, [1, 3, 4])
    cache.crop(3 + accepted)  # Anchor 1 plus accepted draft tokens.
    committed = list(cache.tokens)
    output = _forward(case.target, cache, [0, 2])
    assert torch.equal(torch.random.get_rng_state(), rng)
    expected = torch.stack(
        [
            _native_logprobs(cache.tokens[: i + 1])
            for i in range(len(committed), len(cache.tokens))
        ]
    ).unsqueeze(0)
    if greedy:
        assert torch.equal(output.greedy_token_ids, expected.argmax(-1))
    else:
        assert torch.equal(output.logits, expected)
    assert torch.equal(
        output.hidden_states[1],
        _hidden_for(cache.tokens)[len(committed) :, 0].unsqueeze(0),
    )
    assert "X-data-parallel-rank" not in case.calls[0]["extra_headers"]
    assert all(
        call["extra_headers"]["X-data-parallel-rank"] == "1" for call in case.calls[1:]
    )
    if accepted == 2:
        assert case.matched == [0, 2, 5]  # Full acceptance needs no commit RPC.
    else:
        assert case.matched == [0, 2, 2, len(committed)]
        assert case.calls[2]["prompt"] == committed
        assert case.calls[2]["extra_body"]["kv_transfer_params"]["dsv4_block_verify"][
            "hidden_start"
        ] == len(committed)
    assert len(case.snapshots) == 2  # Confirmed + trial; old ancestors released.
    assert not any(path.exists() for path in case.paths)


def test_cached_target_eviction_recomputes_without_changing_results(cached_fixture):
    case, cache = cached_fixture, cached_fixture.target.new_cache()
    _forward(case.target, cache, [2, 0])
    _forward(case.target, cache, [1, 3, 4])
    cache.crop(3)
    case.snapshots.clear()  # LRU eviction on every TP worker.
    output = _forward(case.target, cache, [2])
    assert case.matched == [0, 2, 0, 3]
    assert torch.equal(output.logits, _native_logprobs([2, 0, 1, 2]).view(1, 1, 5))


def test_cached_target_oversize_snapshot_falls_back_to_full_prefix(cached_fixture):
    case, cache = cached_fixture, cached_fixture.target.new_cache()
    case.save_snapshots = False
    _forward(case.target, cache, [2, 0])
    _forward(case.target, cache, [1, 3, 4])
    cache.crop(3)
    _forward(case.target, cache, [2])
    assert case.matched == [0, 0, 0]
    assert cache.base is cache.trial is None


@pytest.mark.parametrize(
    "metadata",
    [
        torch.tensor([0, 1]),
        torch.tensor([0, 1, 0], dtype=torch.float32),
        torch.tensor([1, 1, 1]),
        torch.tensor([0, 3, 1]),
        torch.tensor([0, 1, 2]),
    ],
)
def test_bad_kv_metadata_never_commits_token_history(cached_fixture, metadata):
    case, cache = cached_fixture, cached_fixture.target.new_cache()
    case.packet_hook = lambda packet: packet.update(kv_reuse_metadata=metadata)
    with pytest.raises(ValueError, match="KV reuse"):
        _forward(case.target, cache, [2, 0])
    assert not cache.tokens
    assert cache.base is cache.trial is cache.dp_rank is None
    assert not any(path.exists() for path in case.paths)


def test_dp_identity_change_and_failed_commit_are_not_hidden(cached_fixture):
    case, cache = cached_fixture, cached_fixture.target.new_cache()
    _forward(case.target, cache, [2, 0])
    _forward(case.target, cache, [1, 3, 4])
    cache.crop(3)
    base = cache.base
    case.transport_failure = True
    with pytest.raises(RuntimeError, match="transport failure"):
        _forward(case.target, cache, [2])
    assert cache.tokens == [2, 0, 1]
    assert cache.base == base
    case.transport_failure = False
    case.packet_hook = lambda packet: packet.update(
        kv_reuse_metadata=torch.tensor([2, 1, 0])
    )
    with pytest.raises(ValueError, match="DP identity"):
        _forward(case.target, cache, [2])
    assert cache.tokens == [2, 0, 1]
    assert cache.base == base


@pytest.fixture
def block_fixture(target_fixture):
    target = target_fixture.target
    target.verification_mode = "block"
    target.hidden_states_path.mkdir()
    case = SimpleNamespace(
        target=target,
        draft=target_fixture.draft,
        report=target_fixture.report,
        calls=[],
        paths=[],
        packet_hook=lambda packet: None,
        response_hook=lambda response: None,
        transport_failure=False,
    )

    def create(**kwargs):
        case.calls.append(kwargs)
        if case.transport_failure:
            raise RuntimeError("simulated block transport failure")
        prefix = kwargs["prompt"]
        request_id = kwargs["extra_body"]["request_id"]
        options = kwargs["extra_body"]["kv_transfer_params"]["dsv4_block_verify"]
        logits_start, hidden_start = options["logits_start"], options["hidden_start"]
        path = target.hidden_states_path / f"cmpl-{request_id}-0.safetensors"
        packet = {
            "token_ids": torch.tensor(prefix, dtype=torch.int64),
            "verification_metadata": torch.tensor(
                [options["version"], len(prefix), logits_start, hidden_start],
                dtype=torch.int64,
            ),
            "layer_ids": torch.tensor([1, 11, 43], dtype=torch.int64),
            "logprobs": torch.stack(
                [
                    _native_logprobs(prefix[: row + 1])
                    for row in range(logits_start, len(prefix))
                ]
            ),
            "hidden_states": _hidden_for(prefix)[hidden_start:].contiguous(),
        }
        if options.get("output_mode") == "greedy":
            packet["greedy_token_ids"] = packet.pop("logprobs").argmax(-1)
        if options.get("profile"):
            packet["server_timings"] = torch.tensor(
                [0.25, 0.05, 0.01], dtype=torch.float64
            )
        case.packet_hook(packet)
        save_file(packet, str(path))
        case.paths.append(path)
        response = SimpleNamespace(
            id=f"cmpl-{request_id}",
            model=target.model_name,
            choices=[SimpleNamespace(prompt_token_ids=prefix)],
            kv_transfer_params={
                "dsv4_block_verify_version": options["version"],
                "hidden_states_path": str(path),
            },
        )
        case.response_hook(response)
        return response

    target.client = SimpleNamespace(completions=SimpleNamespace(create=create))
    return case


def test_block_prefill_exports_last_logprob_and_complete_prompt_hs(block_fixture):
    case = block_fixture
    cache = case.target.new_cache()
    output = _forward(case.target, cache, [2, 0, 3])

    assert len(case.calls) == case.target.num_target_requests == 1
    call = case.calls[0]
    assert call["prompt"] == [2, 0, 3]
    assert call.get("logprobs") is None
    assert call["temperature"] == call["top_p"] == 1.0
    assert call["max_tokens"] == call["n"] == 1
    assert call["frequency_penalty"] == call["presence_penalty"] == 0.0
    assert call["extra_body"]["ignore_eos"] is True
    assert call["extra_body"]["add_special_tokens"] is False
    assert call["extra_body"]["return_token_ids"] is True
    assert call["extra_body"]["top_k"] == call["extra_body"]["min_p"] == 0
    assert call["extra_body"]["repetition_penalty"] == 1.0
    assert call["extra_body"]["kv_transfer_params"] == {
        "dsv4_block_verify": {"version": 1, "logits_start": 2, "hidden_start": 0}
    }
    assert cache.tokens == [2, 0, 3]
    torch.testing.assert_close(
        output.logits, _native_logprobs(cache.tokens).view(1, 1, 5)
    )
    for slot, layer in enumerate(case.draft.target_layer_ids):
        torch.testing.assert_close(
            output.hidden_states[layer], _hidden_for(cache.tokens)[:, slot].unsqueeze(0)
        )
    assert not case.paths[0].exists()


def test_block_verifies_entire_suffix_once_and_returns_only_suffix_hs(block_fixture):
    case = block_fixture
    cache = case.target.new_cache()
    _forward(case.target, cache, [2, 0])
    output = _forward(case.target, cache, [1, 3, 4])

    assert len(case.calls) == case.target.num_target_requests == 2
    assert case.calls[-1]["prompt"] == [2, 0, 1, 3, 4]
    assert case.calls[-1]["extra_body"]["kv_transfer_params"]["dsv4_block_verify"] == {
        "version": 1,
        "logits_start": 2,
        "hidden_start": 2,
    }
    assert output.logits.shape == (1, 3, 5)
    for slot, layer in enumerate(case.draft.target_layer_ids):
        torch.testing.assert_close(
            output.hidden_states[layer],
            _hidden_for(cache.tokens)[2:, slot].unsqueeze(0),
        )


def test_block_crop_excludes_rejected_tokens_from_next_prefix(block_fixture):
    case = block_fixture
    cache = case.target.new_cache()
    _forward(case.target, cache, [2, 0])
    _forward(case.target, cache, [1, 3, 4])
    cache.crop(4)
    output = _forward(case.target, cache, [0, 2])
    assert case.calls[-1]["prompt"] == [2, 0, 1, 3, 0, 2]
    assert output.logits.shape == (1, 2, 5)
    torch.testing.assert_close(
        output.hidden_states[1], _hidden_for(cache.tokens)[4:, 0].unsqueeze(0)
    )


@pytest.mark.parametrize("hidden", [False, True])
def test_block_matches_reference_logits_hs_after_prefill_and_crop(
    block_fixture, monkeypatch, hidden
):
    case = block_fixture
    reference = backend.DSV4OfflineTarget(
        case.draft,
        case.report,
        hidden_states_path=case.target.hidden_states_path,
        client=object(),
        model_name="served-target",
        max_model_len=64,
    )
    monkeypatch.setattr(
        reference,
        "_request",
        lambda prefix, need_hidden: (
            _native_logprobs(prefix).tolist(),
            _hidden_for(prefix) if need_hidden else None,
        ),
    )
    caches = [reference.new_cache(), case.target.new_cache()]
    for tokens in ([2, 0], [1, 3, 4], [0, 2]):
        outputs = [
            _forward(target, cache, tokens, hidden=hidden)
            for target, cache in zip([reference, case.target], caches, strict=True)
        ]
        torch.testing.assert_close(outputs[0].logits, outputs[1].logits)
        if hidden:
            for layer in case.draft.target_layer_ids:
                torch.testing.assert_close(
                    outputs[0].hidden_states[layer], outputs[1].hidden_states[layer]
                )
        else:
            assert outputs[0].hidden_states is outputs[1].hidden_states is None
            assert case.calls[-1]["extra_body"]["kv_transfer_params"][
                "dsv4_block_verify"
            ]["hidden_start"] == len(case.calls[-1]["prompt"])
        assert caches[0].tokens == caches[1].tokens
        if tokens == [1, 3, 4]:
            for cache in caches:
                cache.crop(4)


@pytest.mark.parametrize("keep", [False, True])
def test_block_keep_flag_controls_only_own_packet_cleanup(block_fixture, keep):
    case = block_fixture
    case.target.keep_hidden_states = keep
    unrelated = case.target.hidden_states_path / "other-request.safetensors"
    unrelated.touch()
    _forward(case.target, case.target.new_cache(), [2, 0])
    assert case.paths[-1].exists() is keep
    assert unrelated.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("token_ids", torch.tensor([2, 1], dtype=torch.int64)),
        ("token_ids", torch.tensor([2, 0], dtype=torch.int32)),
        ("verification_metadata", torch.tensor([2, 2, 1, 0], dtype=torch.int64)),
        ("verification_metadata", torch.tensor([1, 2, 0, 0], dtype=torch.int64)),
        ("verification_metadata", torch.tensor([1, 2, 1, 1], dtype=torch.int64)),
        ("verification_metadata", torch.tensor([1, 2, 1, 0], dtype=torch.int32)),
        ("layer_ids", torch.tensor([11, 1, 43], dtype=torch.int64)),
        ("layer_ids", torch.tensor([1, 11, 42], dtype=torch.int64)),
        ("layer_ids", torch.tensor([1, 11, 43], dtype=torch.int32)),
        ("logprobs", torch.zeros(1, 5, dtype=torch.float32)),
        ("logprobs", torch.full((1, 5), -math.inf, dtype=torch.float32)),
        ("logprobs", torch.full((1, 5), math.inf, dtype=torch.float32)),
        ("logprobs", torch.full((1, 5), math.nan, dtype=torch.float32)),
        ("logprobs", torch.zeros(1, 4, dtype=torch.float32)),
        ("logprobs", torch.ones(1, 5, dtype=torch.bfloat16)),
        ("hidden_states", torch.zeros(2, 3, 4, dtype=torch.float32)),
        ("hidden_states", torch.zeros(1, 3, 4, dtype=torch.bfloat16)),
        ("hidden_states", torch.full((2, 3, 4), math.nan, dtype=torch.bfloat16)),
    ],
)
def test_invalid_block_packet_never_commits_cache_and_cleans_owned_packet(
    block_fixture, field, value
):
    case = block_fixture
    cache = case.target.new_cache()
    case.packet_hook = lambda packet: packet.__setitem__(field, value)
    with pytest.raises(ValueError):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert case.target.num_target_requests == 1
    assert not case.paths[-1].exists()


@pytest.mark.parametrize("extra_field", [False, True])
def test_block_packet_rejects_missing_or_extra_schema_fields(
    block_fixture, extra_field
):
    case = block_fixture

    def invalidate(packet):
        if extra_field:
            packet["unknown"] = torch.ones(1)
        else:
            del packet["layer_ids"]

    case.packet_hook = invalidate
    cache = case.target.new_cache()
    with pytest.raises(ValueError, match="fields"):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert not case.paths[-1].exists()


def test_block_packet_accepts_zero_probability_tokens(block_fixture):
    case = block_fixture
    case.packet_hook = lambda packet: packet.__setitem__(
        "logprobs", torch.tensor([[-math.inf, 0.0, -math.inf, -math.inf, -math.inf]])
    )
    output = _forward(case.target, case.target.new_cache(), [2, 0])
    assert output.logits.argmax(-1).item() == 1


@pytest.mark.parametrize("version", [None, True, "1", 2])
def test_missing_or_invalid_block_confirmation_fails_without_fallback(
    block_fixture, version
):
    case = block_fixture
    case.response_hook = lambda response: response.kv_transfer_params.__setitem__(
        "dsv4_block_verify_version", version
    )
    cache = case.target.new_cache()
    with pytest.raises(ValueError, match="protocol version"):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert len(case.calls) == 1
    # Without the atomic block contract, this could still be a legacy writer's file.
    assert case.paths[-1].exists()


def test_block_response_prefix_mismatch_fails_before_cache_commit(block_fixture):
    case = block_fixture
    case.response_hook = lambda response: setattr(
        response.choices[0], "prompt_token_ids", [0]
    )
    cache = case.target.new_cache()
    with pytest.raises(ValueError, match="changed/truncated"):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert not case.paths[-1].exists()


@pytest.mark.parametrize("wrong_id", [False, True])
def test_block_unowned_handle_or_response_never_deletes_a_file(block_fixture, wrong_id):
    case = block_fixture
    unrelated = case.target.hidden_states_path / "someone-else.safetensors"
    unrelated.touch()

    def invalidate(response):
        if wrong_id:
            response.id = "cmpl-someone-elses-request"
        else:
            response.kv_transfer_params["hidden_states_path"] = str(unrelated)

    case.response_hook = invalidate
    cache = case.target.new_cache()
    with pytest.raises(ValueError):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert case.paths[-1].exists()
    assert unrelated.exists()


def test_block_rejects_legacy_writer_lock_without_deleting_active_file(block_fixture):
    case = block_fixture
    case.response_hook = lambda response: Path(
        response.kv_transfer_params["hidden_states_path"] + ".lock"
    ).touch()
    cache = case.target.new_cache()
    with pytest.raises(ValueError, match="writer lock"):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert case.paths[-1].exists()
    assert Path(str(case.paths[-1]) + ".lock").exists()


def test_block_transport_failure_does_not_commit_candidates(block_fixture):
    case = block_fixture
    cache = case.target.new_cache()
    _forward(case.target, cache, [2, 0])
    case.transport_failure = True
    with pytest.raises(RuntimeError, match="block transport failure"):
        _forward(case.target, cache, [1, 3])
    assert cache.tokens == [2, 0]
    assert len(case.calls) == case.target.num_target_requests == 2


@pytest.mark.parametrize("mode", ["reference", "block", "greedy"])
@pytest.mark.parametrize(
    "body", ["", '{"choices":[', '{\r\n"text":"\u793a\u4f8b", "probability":-inf}']
)
def test_real_sdk_bad_json_is_captured_without_retry_or_cache_commit(
    target_fixture, tmp_path, mode, body
):
    requests = []

    def reply(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=body.encode("utf-8"),
        )

    output_dir = tmp_path / "output"
    with openai.OpenAI(
        api_key="fixture-secret-must-not-be-saved",
        base_url="http://target.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(reply), trust_env=False),
    ) as client:
        target = backend.DSV4OfflineTarget.from_contract(
            target_fixture.report,
            target_fixture.draft.target_layer_ids,
            hidden_states_path=tmp_path / "hs",
            client=client,
            model_name="fixture-target",
            max_model_len=64,
            verification_mode="block" if mode == "greedy" else mode,
        )
        if mode == "greedy":
            target.configure_evaluation(
                temperature=0.0, requires_target_logits=False, block_output="auto"
            )
        cache = target.new_cache()
        cache.tokens = [2, 0]
        with (
            pytest.raises(json.JSONDecodeError) as caught,
            capture_sample_failure(
                args=SimpleNamespace(output_dir=output_dir),
                path=tmp_path / "alpaca.jsonl",
                dataset="alpaca",
                selected_index=8,
                record={"instruction": "fixture"},
            ),
        ):
            _forward(target, cache, [1, 3])

    assert caught.value.doc == body
    assert len(requests) == target.num_target_requests == 1
    assert cache.tokens == [2, 0]
    (path,) = output_dir.glob("errors/*/error.json")
    error_text = path.read_text(encoding="utf-8")
    payload = json.loads(error_text)
    request = payload["sample"]["last_target_request"]
    sent = json.loads(requests[0].content)
    assert request["request_id"] == sent["request_id"]
    assert request["prefix_token_ids"] == sent["prompt"]
    assert request["prefix_length"] == len(sent["prompt"])
    assert request["failed_during_rpc"] is True
    assert request["output_mode"] == ("greedy" if mode == "greedy" else "logprobs")
    assert "fixture-secret-must-not-be-saved" not in error_text
    assert "Authorization" not in error_text
    assert (path.parent / "response_body.txt").read_bytes() == body.encode("utf-8")


@pytest.mark.parametrize("mode", ["reference", "block"])
def test_backend_metadata_identifies_transport_but_not_online_speedup(tmp_path, mode):
    evaluator = _load_evaluator()
    args = SimpleNamespace(
        output_dir=tmp_path,
        hidden_states_path=tmp_path / "hs",
        dsv4_verification_mode=mode,
        dsv4_max_model_len=4096,
        temperature=1.0,
    )
    evaluator._write_backend_metadata(
        args, {"model_path": "target", "checkpoint_signature": "test"}
    )
    metadata = json.loads((tmp_path / "eval_backend.json").read_text(encoding="utf-8"))
    assert metadata["verification_mode"] == mode
    assert metadata["online_speedup_benchmark"] is False
    assert metadata["verification"] == (
        "full-prefix-block-recompute"
        if mode == "block"
        else "full-prefix-per-position-recompute"
    )
    assert metadata["position_accept_rates"] == "accepted_prefix_count / proposed_count"


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("accepted_eos", [False, True])
def test_block_reference_acceptance_and_eos_statistics_match(
    block_fixture, monkeypatch, temperature, accepted_eos
):
    case = block_fixture
    evaluator = _load_evaluator()
    probabilities = torch.tensor(
        [0.1, 0.1, 0.1, 0.1, 0.6] if accepted_eos else [0.1, 0.2, 0.4, 0.2, 0.1]
    )
    logprobs = probabilities.log()
    case.packet_hook = lambda packet: packet.__setitem__(
        "logprobs", logprobs.repeat(packet["logprobs"].shape[0], 1)
    )
    reference = backend.DSV4OfflineTarget(
        case.draft,
        case.report,
        hidden_states_path=case.target.hidden_states_path,
        client=object(),
        model_name="served-target",
        max_model_len=64,
    )
    monkeypatch.setattr(
        reference,
        "_request",
        lambda prefix, need_hidden: (
            logprobs.tolist(),
            _hidden_for(prefix) if need_hidden else None,
        ),
    )
    monkeypatch.setattr(torch, "rand_like", lambda values: torch.full_like(values, 0.9))
    monkeypatch.setattr(evaluator, "sample_from_probs", lambda probs: probs.argmax(-1))
    candidates = [4, 4] if accepted_eos else [2, 1]
    draft_probs = probabilities.repeat(1, 2, 1)
    if not accepted_eos:
        draft_probs[:, 1] = torch.tensor([0.1, 0.5, 0.1, 0.2, 0.1])
    proposal = evaluator.DraftProposal(
        draft_token_count=2,
        verify_input_ids=torch.tensor([[3, *candidates]]),
        draft_probs=draft_probs,
    )
    results = []
    for target in (reference, case.target):
        cache = target.new_cache()
        _forward(target, cache, [2, 0])
        results.append(
            evaluator.verify_draft_tokens(
                target_model=target,
                proposal=proposal,
                position_ids=torch.arange(8).unsqueeze(0),
                start=2,
                past_key_values_target=cache,
                temperature=temperature,
                max_proposal_tokens=2,
                current_token_ids=torch.tensor([[3]]),
                stop_token_ids=[4],
            )
        )
    for field in (
        "target_probs",
        "accept_prefix_mask",
        "accept_probs",
        "support_accept_rates",
        "next_token",
        "committed_tokens",
    ):
        torch.testing.assert_close(
            getattr(results[0], field), getattr(results[1], field)
        )
    for result in results:
        assert result.accepted_draft_tokens == 1
        assert result.terminated_by_stop_token is accepted_eos
        assert result.effective_proposal_length == (1 if accepted_eos else 2)
        assert result.accept_probs.shape[-1] == (1 if accepted_eos else 2)
    assert len(case.calls) == 2


def test_block_initial_eos_ends_before_any_proposal(block_fixture, monkeypatch):
    case = block_fixture
    evaluator = _load_evaluator()
    case.packet_hook = lambda packet: packet.__setitem__(
        "logprobs", torch.tensor([[-math.inf, -math.inf, -math.inf, -math.inf, 0.0]])
    )

    def unexpected(**kwargs):
        pytest.fail("Initial EOS must not initialize draft context or propose tokens")

    result = evaluator.generate_decoding_sample(
        target_model=case.target,
        input_ids=torch.tensor([[2, 0]]),
        max_new_tokens=3,
        max_proposal_tokens=2,
        temperature=0.0,
        stop_token_ids=[4],
        init_context=unexpected,
        propose=unexpected,
        update=unexpected,
    )
    assert result.output_ids.tolist() == [[2, 0, 4]]
    assert result.proposal_lengths == result.accepted_draft_lengths == []
    assert result.accept_prob_lists == result.support_accept_rate_lists == []
    assert case.target.num_target_requests == 1


def test_block_last_token_uses_target_only_at_exact_context_limit(
    block_fixture, monkeypatch
):
    case = block_fixture
    evaluator = _load_evaluator()
    case.target.max_model_len = 4
    cache = case.target.new_cache()
    monkeypatch.setattr(case.target, "new_cache", lambda: cache)
    packet_shapes = []
    case.packet_hook = lambda packet: packet_shapes.append(packet["logprobs"].shape)

    def unexpected(*args, **kwargs):
        pytest.fail("A target-only final token must not propose or update a draft")

    result = evaluator.generate_decoding_sample(
        target_model=case.target,
        input_ids=torch.tensor([[2, 0]]),
        max_new_tokens=2,
        max_proposal_tokens=2,
        temperature=0.0,
        stop_token_ids=None,
        init_context=lambda **kwargs: None,
        propose=unexpected,
        update=unexpected,
    )

    assert result.output_ids.tolist() == [[2, 0, 4, 4]]
    assert result.num_output_tokens == 2
    assert result.proposal_lengths == result.accepted_draft_lengths == [0]
    assert result.accept_prob_lists == result.support_accept_rate_lists == [[]]
    assert cache.tokens == [2, 0, 4]
    assert len(case.calls) == case.target.num_target_requests == 2
    assert [call["prompt"] for call in case.calls] == [[2, 0], [2, 0, 4]]
    assert case.calls[-1]["extra_body"]["kv_transfer_params"]["dsv4_block_verify"] == {
        "version": 1,
        "logits_start": 2,
        "hidden_start": 2,
    }
    assert packet_shapes == [(1, 5), (1, 5)]


def test_block_corrupt_packet_does_not_commit_existing_prefix(block_fixture):
    case = block_fixture
    cache = case.target.new_cache()
    _forward(case.target, cache, [2, 0])
    case.response_hook = lambda response: Path(
        response.kv_transfer_params["hidden_states_path"]
    ).write_bytes(b"not a safetensors packet")
    with pytest.raises(Exception, match="header"):
        _forward(case.target, cache, [1, 3])
    assert cache.tokens == [2, 0]
    assert not case.paths[-1].exists()


def test_block_bad_suffix_packet_does_not_commit_candidates(block_fixture):
    case = block_fixture
    cache = case.target.new_cache()
    _forward(case.target, cache, [2, 0])
    case.packet_hook = lambda packet: packet.__setitem__(
        "verification_metadata", torch.tensor([1, 4, 1, 2], dtype=torch.int64)
    )
    with pytest.raises(ValueError, match="verification_metadata"):
        _forward(case.target, cache, [1, 3])
    assert cache.tokens == [2, 0]
    assert not case.paths[-1].exists()


@pytest.mark.parametrize("temperature", [0.0, 0.7, -1.0])
@pytest.mark.parametrize("requires_logits", [False, True])
@pytest.mark.parametrize("policy", ["auto", "full"])
@pytest.mark.parametrize("mode", ["block", "reference"])
def test_compact_mode_is_gated_by_all_consumers(
    target_fixture, temperature, requires_logits, policy, mode
):
    target = target_fixture.target
    target.verification_mode = mode
    target.configure_evaluation(
        temperature=temperature,
        requires_target_logits=requires_logits,
        block_output=policy,
    )
    compact = (
        mode == "block"
        and policy == "auto"
        and temperature == 0
        and not requires_logits
    )
    assert target.block_output_mode == ("greedy" if compact else "logprobs")
    assert target.block_protocol_version == (2 if compact else 1)


@pytest.mark.parametrize("candidates", [[3, 2], [3, 0], [4, 0]])
@pytest.mark.parametrize("stop_ids", [None, [3]])
@pytest.mark.parametrize("profile", [False, True])
def test_compact_acceptance_eos_and_rng_match_full_probabilities(
    block_fixture, candidates, stop_ids, profile
):
    case = block_fixture
    evaluator = _load_evaluator()
    case.target.profiler.enabled = profile
    proposal = evaluator.DraftProposal(
        draft_token_count=2,
        verify_input_ids=torch.tensor([[3, *candidates]]),
        draft_probs=torch.nn.functional.one_hot(torch.tensor([candidates]), 5).float(),
    )
    outputs, rng_states = [], []
    for policy in ("full", "auto"):
        case.target.configure_evaluation(
            temperature=0.0, requires_target_logits=False, block_output=policy
        )
        cache = case.target.new_cache()
        prefill = _forward(case.target, cache, [2, 0])
        torch.manual_seed(781)
        # Includes the prefill multinomial, all proposal draws and EOS continuation.
        evaluator.sample_from_probs(evaluator.target_output_to_probs(prefill, 0.0))
        outputs.append(
            evaluator.verify_draft_tokens(
                target_model=case.target,
                proposal=proposal,
                position_ids=torch.arange(8).unsqueeze(0),
                start=2,
                past_key_values_target=cache,
                temperature=0.0,
                max_proposal_tokens=2,
                current_token_ids=torch.tensor([[3]]),
                stop_token_ids=stop_ids,
            )
        )
        rng_states.append(torch.get_rng_state())
        assert cache.tokens == [2, 0, 3, *candidates]
    for field in (
        "target_probs",
        "accept_prefix_mask",
        "accept_probs",
        "support_accept_rates",
        "next_token",
        "committed_tokens",
    ):
        assert torch.equal(getattr(outputs[0], field), getattr(outputs[1], field))
    for field in (
        "accepted_draft_tokens",
        "effective_proposal_length",
        "terminated_by_stop_token",
    ):
        assert getattr(outputs[0], field) == getattr(outputs[1], field)
    assert torch.equal(*rng_states)
    assert outputs[1].target_output.logits is None
    assert all(not path.exists() for path in case.paths)
    if profile:
        stats = case.target.profiler.snapshot()
        assert stats["stages"]["target_rpc"]["calls"] == 4
        assert stats["stages"]["server_forward"] == {"seconds": 1.0, "calls": 4}
        assert stats["counters"]["greedy_packets"] == 2
        assert stats["counters"]["logprobs_packets"] == 2
        assert stats["counters"]["target_packet_bytes"] > 0


@pytest.mark.parametrize(
    "bad_ids",
    [
        torch.tensor([5]),
        torch.tensor([-1]),
        torch.tensor([1.0]),
        torch.tensor([[1]]),
        torch.tensor([], dtype=torch.int64),
    ],
)
def test_invalid_compact_ids_do_not_commit_cache(block_fixture, bad_ids):
    case = block_fixture
    case.target.configure_evaluation(
        temperature=0.0, requires_target_logits=False, block_output="auto"
    )
    cache = case.target.new_cache()
    _forward(case.target, cache, [2, 0])
    case.packet_hook = lambda packet: packet.__setitem__("greedy_token_ids", bad_ids)
    with pytest.raises(ValueError, match="greedy token IDs"):
        _forward(case.target, cache, [3])
    assert cache.tokens == [2, 0]
    assert not case.paths[-1].exists()


@pytest.mark.parametrize(
    "bad_timings",
    [
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64),
        torch.tensor([math.nan, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([math.inf, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    ],
)
def test_invalid_server_timings_do_not_commit_cache(block_fixture, bad_timings):
    case = block_fixture
    case.target.profiler.enabled = True
    case.packet_hook = lambda packet: packet.__setitem__("server_timings", bad_timings)
    cache = case.target.new_cache()
    with pytest.raises(ValueError, match="server timings"):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert "server_forward" not in case.target.profiler.stages


def test_compact_refuses_stale_server_confirmation(block_fixture):
    case = block_fixture
    case.target.configure_evaluation(
        temperature=0.0, requires_target_logits=False, block_output="auto"
    )
    case.response_hook = lambda response: response.kv_transfer_params.update(
        dsv4_block_verify_version=1
    )
    cache = case.target.new_cache()
    with pytest.raises(ValueError, match="Update/restart"):
        _forward(case.target, cache, [2, 0])
    assert cache.tokens == []
    assert case.paths[
        -1
    ].exists()  # Do not remove a file without matching confirmation.


def test_compact_output_cannot_be_used_with_nonzero_temperature(block_fixture):
    target = block_fixture.target
    target.configure_evaluation(
        temperature=0.0, requires_target_logits=False, block_output="auto"
    )
    output = _forward(target, target.new_cache(), [2, 0])
    with pytest.raises(ValueError, match="requires temperature=0"):
        _load_evaluator().target_output_to_probs(output, 1.0)


@pytest.mark.parametrize("anchor", [False, True])
@pytest.mark.parametrize("correction_mode", [None, "logits", "hidden"])
@pytest.mark.parametrize("logit_feedback", [None, False, True])
def test_runner_keeps_real_logits_when_correction_consumes_them(
    block_fixture, anchor, correction_mode, logit_feedback
):
    target, draft = block_fixture.target, block_fixture.draft
    draft.config.sample_from_anchor = anchor
    if logit_feedback is not None:
        draft.config.correction_logit_feedback = logit_feedback
    draft.block_size = 3
    draft.use_draft_vocab = False
    draft.correction_head = (
        SimpleNamespace(output_mode=correction_mode) if correction_mode else None
    )
    evaluator = _load_evaluator()
    runner = evaluator.DSparkOfflineRunner(
        target, draft, None, SimpleNamespace(temperature=0.0)
    )
    needs_logits = (
        correction_mode == "logits" and not anchor and logit_feedback is not False
    )
    assert runner.uses_initial_correction_logits is needs_logits
    assert target.block_output_mode == ("logprobs" if needs_logits else "greedy")


@pytest.mark.parametrize("max_new_tokens", [1, 2, 5, 9])
@pytest.mark.parametrize("stop_ids", [None, [3], [2]])
def test_compact_complete_decode_matches_tokens_statistics_and_rng(
    block_fixture, max_new_tokens, stop_ids
):
    target = block_fixture.target
    evaluator = _load_evaluator()
    results, rng_states = [], []

    def propose(*, context, output_ids, position_ids, start, stop_token_ids):
        probabilities = torch.nn.functional.one_hot(torch.tensor([[2, 4]]), 5).float()
        candidates = evaluator.sample_from_probs(probabilities)
        return evaluator.DraftProposal(
            draft_token_count=2,
            verify_input_ids=torch.cat(
                [output_ids[:, start : start + 1], candidates], 1
            ),
            draft_probs=probabilities,
        )

    for policy in ("full", "auto"):
        target.configure_evaluation(
            temperature=0.0, requires_target_logits=False, block_output=policy
        )
        torch.manual_seed(713)
        results.append(
            evaluator.generate_decoding_sample(
                target_model=target,
                input_ids=torch.tensor([[1, 0]]),
                max_new_tokens=max_new_tokens,
                max_proposal_tokens=2,
                temperature=0.0,
                stop_token_ids=stop_ids,
                init_context=lambda **kwargs: None,
                propose=propose,
                update=lambda *args: None,
            )
        )
        rng_states.append(torch.get_rng_state())
    assert torch.equal(results[0].output_ids, results[1].output_ids)
    for field in (
        "num_output_tokens",
        "proposal_lengths",
        "accepted_draft_lengths",
        "accept_prob_lists",
        "support_accept_rate_lists",
    ):
        assert getattr(results[0], field) == getattr(results[1], field)
    assert torch.equal(*rng_states)
