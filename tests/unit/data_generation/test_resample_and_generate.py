"""Real tiny Qwen3 decode and offline publication, with the HTTP transport mocked."""

import asyncio
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from datasets import config, load_from_disk
from hs_connectors.speczip import SpecZipCodec
from safetensors.torch import load_file, save_file
from transformers import Qwen3Model

from scripts.hs_compression import resample_and_generate as runner
from scripts.launch_vllm import _save_checkpoint_sha256
from tests.integration.conftest import TINY_QWEN3_CONFIG


@pytest.fixture
def short_cache(monkeypatch):
    # datasets repeats the absolute cache path in the lock filename on Windows.
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        monkeypatch.setattr(config, "HF_DATASETS_CACHE", Path(directory))
        yield


@pytest.fixture
def recipe(tmp_path, short_cache):
    model = tmp_path / "target"
    model.mkdir()
    (model / "config.json").write_text(TINY_QWEN3_CONFIG.to_json_string())
    (model / "model.safetensors").write_bytes(b"original weights")
    _save_checkpoint_sha256(model, str(model))
    spool = tmp_path / "spool"
    spool.mkdir()
    records = [
        {
            "id": "x",
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Stale answer"},
                {"role": "user", "content": "Second"},
            ],
        },
        {"id": "y", "messages": [{"role": "user", "content": "EOS only"}]},
    ]
    source = tmp_path / "chat.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in records))
    return [
        "--model",
        str(model),
        "--dataset",
        str(source),
        "--target-layer-ids",
        "1",
        "--output-dir",
        str(tmp_path / "result"),
        "--spool",
        str(spool),
        "--provenance-dir",
        str(model),
        "--max-tokens",
        "2",
        "--concurrency",
        "1",
        "--endpoint",
        "http://localhost/v1",
    ]


def _response(
    tmp_path,
    prompt,
    reply,
    *,
    text="Fresh",
    reason="stop",
    ids=None,
    hs=None,
    codec=None,
):
    ids = prompt + reply if ids is None else ids
    path = tmp_path / "spool" / f"req-{prompt[-1]}.safetensors"
    if hs is None:
        hs = torch.randn(len(ids), 2, TINY_QWEN3_CONFIG.hidden_size).bfloat16()
    tensors = {"token_ids": torch.tensor(ids), "hidden_states": hs}
    save_file(codec.encode(tensors) if codec else tensors, path)
    return {
        "prompt_token_ids": prompt,
        "choices": [
            {"token_ids": reply, "finish_reason": reason, "message": {"content": text}}
        ],
        "kv_transfer_params": {"hidden_states_path": str(path)},
    }


@torch.inference_mode()
def _decode(model, ids):
    tokens = torch.tensor([ids])
    prefix = model(tokens[:, :-1], use_cache=True, output_hidden_states=True)
    last = model(
        tokens[:, -1:],
        past_key_values=prefix.past_key_values,
        use_cache=True,
        output_hidden_states=True,
    )
    full = model(tokens, use_cache=False, output_hidden_states=True)
    layers = []
    for layer in [1, 2]:
        decoded = torch.cat(
            (prefix.hidden_states[layer], last.hidden_states[layer]), dim=1
        )
        torch.testing.assert_close(
            decoded, full.hidden_states[layer], atol=1e-5, rtol=1e-5
        )
        layers.append(decoded[0])
    return torch.stack(layers, 1).bfloat16()


def test_preserves_final_token_and_supervision(recipe, tmp_path, monkeypatch):
    model = Qwen3Model(copy.deepcopy(TINY_QWEN3_CONFIG)).eval()
    cases = {
        "First": ([11, 12], [21, 0], "Fresh", "stop"),
        "Second": ([11, 12, 21, 0, 13], [22, 23], "Next", "length"),
        "EOS only": ([14], [0], "", "stop"),
    }
    expected = []

    async def post(_session, endpoint, payload):
        assert endpoint.endswith("/v1/chat/completions")
        assert payload["return_token_ids"] is True
        assert payload["kv_transfer_params"] == {
            "include_output_tokens": True,
            "speculators_complete_hs": True,
        }
        question = payload["messages"][-1]["content"]
        if question == "Second":
            assert payload["messages"][-2]["content"] == "Fresh"
        prompt, reply, text, reason = cases[question]
        states = _decode(model, prompt + reply)
        expected.append(states)
        return _response(tmp_path, prompt, reply, text=text, reason=reason, hs=states)

    monkeypatch.setattr(runner, "_post_chat", post)
    runner.main(recipe)
    root = tmp_path / "result"
    dataset = load_from_disk(str(root / "data"))
    assert len(dataset) == len(expected) == len(cases)
    for index, (prompt, reply, _, _) in enumerate(cases.values()):
        tensors = load_file(root / "hidden_states" / f"hs_{index}.safetensors")
        assert torch.equal(tensors["hidden_states"], expected[index])
        assert dataset[index]["input_ids"].tolist() == prompt + reply
        assert tensors["token_ids"].tolist() == prompt + reply
        assert dataset[index]["loss_mask"].tolist() == [0] * len(prompt) + [1] * len(
            reply
        )
    runner.main(recipe)
    assert len(expected) == len(cases)
    with pytest.raises(ValueError, match="Incompatible"):
        runner.main([*recipe, "--max-samples", "1"])


def test_ready_check_needs_no_server_and_detects_weight_changes(
    recipe, tmp_path, monkeypatch
):
    check = [*recipe, "--check-ready"]
    with pytest.raises(FileNotFoundError, match="ready.json"):
        runner.main(check)
    assert not (tmp_path / "result").exists()

    async def post(*_args):
        return _response(tmp_path, [1, 2], [3, 0])

    monkeypatch.setattr(runner, "_post_chat", post)
    runner.main(recipe)
    (tmp_path / "spool").rmdir()
    (tmp_path / "target" / "checkpoint_sha256.txt").unlink()
    monkeypatch.setattr(
        runner, "_generate", lambda *_args: pytest.fail("Unexpected generation")
    )
    runner.main(check)
    (tmp_path / "target" / "model.safetensors").write_bytes(b"new weights")
    with pytest.raises(ValueError, match="Incompatible"):
        runner.main(check)


def test_replay_once_and_resume_after_mismatch(recipe, tmp_path, monkeypatch):
    history = []
    root = tmp_path / "result"

    async def post(_session, endpoint, payload):
        if endpoint.endswith("/chat/completions"):
            question = payload["messages"][-1]["content"]
            history.append(question)
            if question == "First":
                return _response(tmp_path, [4], [5, 0], ids=[4, 5])
            if question == "Second":
                return _response(tmp_path, [4, 5, 0, 6], [7])
            return _response(
                tmp_path, [8], [0], ids=[9, 0] if history.count(question) == 1 else None
            )
        history.append("replay")
        assert endpoint.endswith("/v1/completions")
        assert "kv_transfer_params" not in payload
        assert payload["prompt"] == [4, 5, 0]
        assert payload["max_tokens"] == 1
        assert payload["add_special_tokens"] is False
        return _response(tmp_path, payload["prompt"], [99], ids=payload["prompt"])

    monkeypatch.setattr(runner, "_post_chat", post)
    with pytest.raises(ValueError, match="Token ids"):
        runner.main(recipe)
    assert not (root / "ready.json").exists()
    assert not (root / "data").exists()
    runner.main(recipe)
    assert history == ["First", "replay", "Second", "EOS only", "EOS only"]
    assert load_from_disk(str(root / "data"))[0]["input_ids"].tolist() == [4, 5, 0]
    assert json.loads((root / "ready.json").read_text()) == {
        "conversations": 2,
        "rows": 3,
        "backend": "file",
        "max_seq_len": 5,
        "replays": 1,
    }


def test_concurrent_packed_responses_stay_in_source_order(
    recipe, tmp_path, monkeypatch
):
    batch = torch.randn(128, 2, TINY_QWEN3_CONFIG.hidden_size).bfloat16()
    codec = SpecZipCodec.fit(lambda: [batch])
    codebook = tmp_path / "speczip.safetensors"
    codec.save(codebook)
    order = []
    other_started = asyncio.Event()
    prompts = {"First": 11, "Second": 12, "EOS only": 13}

    async def post(_session, _endpoint, payload):
        question = payload["messages"][-1]["content"]
        if question == "First":
            await asyncio.wait_for(other_started.wait(), timeout=5)
        elif question == "EOS only":
            other_started.set()
        order.append(question)
        prompt_id = prompts[question]
        return _response(
            tmp_path, [prompt_id], [0], hs=batch[prompt_id : prompt_id + 2], codec=codec
        )

    monkeypatch.setattr(runner, "_post_chat", post)
    runner.main([*recipe, "--concurrency", "2", "--speczip-codec", str(codebook)])
    assert order == ["EOS only", "First", "Second"]
    root = tmp_path / "result"
    assert json.loads((root / "ready.json").read_text())["backend"] == "speczip"
    for index, prompt_id in enumerate(prompts.values()):
        packed = load_file(root / "hidden_states" / f"hs_{index}.safetensors")
        assert packed["token_ids"].tolist() == [prompt_id, 0]
        assert torch.equal(
            codec.decode(packed)["hidden_states"][:, -1],
            batch[prompt_id : prompt_id + 2, -1],
        )


def test_failed_second_turn_never_publishes_partial_chat(recipe, tmp_path, monkeypatch):
    async def fail(_session, _endpoint, payload):
        if len(payload["messages"]) > 1:
            raise ValueError("generation failed")
        return _response(tmp_path, [11], [12, 0])

    monkeypatch.setattr(runner, "_post_chat", fail)
    with pytest.raises(ValueError, match="generation failed"):
        runner.main(recipe)
    work = tmp_path / "result" / ".work"
    assert not list((work / "commits").iterdir())
    assert not list(work.glob("*.safetensors"))
