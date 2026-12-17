"""Contracts for the optional LEAGLE Ascend C loss."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from speculators.models.leagle import ascend_loss
from speculators.models.leagle.teacher_cache import TeacherLookupPlan, cached_terms
from speculators.models.metrics import resolve_training_loss

from .test_leagle import make_model
from .test_leagle_training_diagnostics import packed_batch


@pytest.mark.parametrize(
    ("name", "cores"),
    [
        ("Ascend910B1", 48),
        ("Ascend910B2C", 32),
        ("Ascend910B4-1", 20),
        ("Ascend910_9372", 40),
        ("Ascend910_9391", 64),
    ],
)
def test_device_family_without_architecture(name, cores):
    # Vary the reported resource counts independently of the model names.
    props = SimpleNamespace(name=name, vector_core_num=cores, ubuf_size=None)
    npu = SimpleNamespace(get_device_properties=Mock(return_value=props))
    assert ascend_loss._vector_cores(npu, 2) == cores
    npu.get_device_properties.assert_called_once_with(2)


@pytest.mark.parametrize("arch", [2201, "dav-2201", "2201", "DAV_2201"])
def test_explicit_architecture_without_known_name(arch):
    props = SimpleNamespace(npu_arch=arch, vector_core_num=24, ubuf_size=192 * 1024)
    npu = SimpleNamespace(
        get_device_properties=lambda _: props, is_bf16_supported=lambda: True
    )
    assert ascend_loss._vector_cores(npu, 0) == 24


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "Ascend910B"},
        {"name": "Ascend310P3"},
        {"name": "unknown"},
        {"npu_arch": "dav-3510"},
        {"vector_core_num": None},
        {"vector_core_num": 0},
        {"vector_core_num": -1},
        {"ubuf_size": 192 * 1024 - 1},
        {"ubuf_size": 0},
        {"ub_size_per_core": 128 * 1024},
        {"ub_size": 0},
    ],
)
def test_incompatible_npu_skips_library(monkeypatch, overrides):
    props = SimpleNamespace(
        **{"name": "Ascend910B2", "vector_core_num": 40, **overrides}
    )
    npu = SimpleNamespace(get_device_properties=lambda _: props)
    monkeypatch.setattr(torch, "get_device_module", lambda _: npu)
    # Bypass the process cache so each synthetic device is checked separately.
    assert ascend_loss._load.__wrapped__(0) is None


def test_missing_or_failed_device_queries():
    props = SimpleNamespace(vector_core_num=32)
    npu = SimpleNamespace(
        get_device_properties=lambda _: props,
        get_device_name=lambda _: "Ascend910_9382",
        is_bf16_supported=Mock(return_value=True),
    )
    assert ascend_loss._vector_cores(npu, 0) == 32
    npu.is_bf16_supported.return_value = False
    assert ascend_loss._vector_cores(npu, 0) is None
    npu.is_bf16_supported.side_effect = RuntimeError("driver query failed")
    assert ascend_loss._vector_cores(npu, 0) is None
    assert ascend_loss._vector_cores(SimpleNamespace(), 0) is None


@pytest.mark.parametrize(("rows", "cores"), [(17, 32), (64, 40), (64, 48), (1025, 48)])
def test_both_launches_use_device_core_count(monkeypatch, rows, cores):
    # Replace only projection and device calls. Exercise the real autograd wrapper.
    npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=1))
    monkeypatch.setattr(torch, "get_device_module", lambda _: npu)
    logs = torch.zeros(rows, 8, dtype=torch.bfloat16)
    monkeypatch.setattr(
        ascend_loss, "_project", lambda *_: (logs, logs.float()[None], None)
    )
    lib = Mock()
    h = torch.zeros(1, rows, 4, dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(8, 4, dtype=torch.bfloat16)
    slots = torch.arange(rows)
    ce, tv, _ = ascend_loss._VectorLoss.apply(
        h, w, logs.float()[None], slots, slots[None], False, (lib, cores)
    )
    # The mock launch leaves the loss buffers uninitialized. Supply gradients directly.
    torch.autograd.backward((ce, tv), (torch.ones_like(ce), torch.ones_like(tv)))
    launches = [call.args[-3:] for call in lib.launch_native_v2.call_args_list]
    assert launches == [(min(rows, cores), 8, 0), (min(rows, cores), 8, 1)]


@pytest.mark.parametrize(
    ("vocab", "pitch"), [(1, 64), (255, 64), (256, 64), (257, 128), (151936, 38016)]
)
def test_mask_row_pitch(vocab, pitch):
    assert ascend_loss._mask_bytes(vocab) == pitch


def test_stale_library_rejected_before_launch(monkeypatch):
    monkeypatch.setattr(ascend_loss, "_vector_cores", lambda *_: 40)
    monkeypatch.setattr(torch, "get_device_module", lambda _: None)
    monkeypatch.setattr(ascend_loss, "_LIBRARY", SimpleNamespace(is_file=lambda: True))
    legacy = SimpleNamespace(launch_native=Mock(), leagle_gate_bytes=lambda: 38016)
    monkeypatch.setattr(ascend_loss.ctypes, "CDLL", lambda _: legacy)
    with pytest.raises(RuntimeError, match="Rebuild"):
        ascend_loss._load.__wrapped__(0)
    legacy.launch_native.assert_not_called()


def test_packed_tv_derivative():
    # The second and third entries tie. Selecting either full side gives
    # the wrong derivative when only some probabilities in a row are equal.
    logits = torch.zeros(3, 4, requires_grad=True)
    q = logits.softmax(-1)
    p = torch.tensor([[0.375, 0.25, 0.25, 0.125]]).expand_as(q)
    scale = torch.tensor([0.9, -0.1, 0.0])
    tv = 1 - torch.minimum(q, p).sum(-1)
    (expected,) = torch.autograd.grad(tv, logits, scale)
    weight = (q <= p).float() - 0.5 * (q == p).float()
    saved = (q * weight).sum(-1, keepdim=True)
    actual = -scale[:, None] * q * (weight - saved)
    torch.testing.assert_close(actual, expected)


def test_layout_guards():
    # Validate full-size layouts without allocating the vocabulary matrices.
    with torch.device("meta"):
        h = torch.empty(1, 512, 2560)
        w = torch.empty(151936, 2560, dtype=torch.bfloat16)
        p = torch.empty(1, 30, 151936)
        slots = torch.empty(512, dtype=torch.long)
        ids = torch.empty(1, 30, dtype=torch.long)
        supported = ascend_loss._supported_inputs
        assert supported(h, w, p, slots, ids)
        assert not supported(h, w, p.bfloat16(), slots, ids)
        assert not supported(h, w, p, slots.int(), ids)
        assert not supported(h, w, p, slots, ids[:, :-1])
        assert not supported(h, w, p, slots[:-1], ids)
        assert not supported(h, w, p, slots, ids.int())
        assert not supported(h, w.t().contiguous().t(), p, slots, ids)
        assert not supported(h, w.requires_grad_(), p, slots, ids)


@pytest.mark.parametrize("rows", [0, 511, 512, 513, 1024, 4097, 2**31])
def test_chunk_length_is_runtime(rows):
    with torch.device("meta"):
        hidden = torch.empty(1, rows, 128)
        weight = torch.empty(32001, 128, dtype=torch.bfloat16)
        teacher = torch.empty(1, 7, 32001)
        slots = torch.empty(rows, dtype=torch.long)
        ids = torch.empty(1, 7, dtype=torch.long)
        assert ascend_loss._supported_inputs(hidden, weight, teacher, slots, ids) == (
            0 < rows < 2**31
        )


@pytest.mark.parametrize(
    ("vocab", "width"), [(1, 64), (32000, 768), (128257, 4096), (256000, 8192)]
)
def test_runtime_widths(vocab, width):
    with torch.device("meta"):
        h = torch.empty(1, 17, width)
        w = torch.empty(vocab, width, dtype=torch.bfloat16)
        p = torch.empty(1, 7, vocab)
        slots = torch.empty(17, dtype=torch.long)
        ids = torch.empty(1, 7, dtype=torch.long)
        supported = ascend_loss._supported_inputs
        assert supported(h, w, p, slots, ids)
        assert not supported(h, w, torch.empty(1, 7, vocab + 1), slots, ids)
        assert not supported(torch.empty(1, 17, width + 1), w, p, slots, ids)
        for invalid in (0, 2**24 + 1):
            assert not supported(
                h,
                torch.empty(invalid, width, dtype=w.dtype),
                torch.empty(1, 7, invalid),
                slots,
                ids,
            )


def test_cpu_training_with_switch_set(monkeypatch):
    def reject_load(*_args):
        pytest.fail("CPU training must not load the Ascend library")

    monkeypatch.setattr(ascend_loss, "_load", reject_load)
    model = make_model(layers=1, loops=1, attention="sdpa").train()
    inputs = packed_batch()
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("LEAGLE_ASCEND_VECTOR_LOSS", enabled)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(116)
        _, loss, _ = model(
            **inputs,
            ttt_steps=3,
            max_anchors=3,
            leagle_masked_head=True,
            leagle_chunked_loss=True,
            leagle_teacher_cache=True,
            leagle_cache_teacher_indices=True,
            leagle_teacher_cache_supervised=True,
            loss_config=resolve_training_loss(
                '{"tv":0.9,"ce":0.1}', loss_implementation="eager"
            ),
        )
        loss.backward()
        results.append((loss.detach(), [p.grad for p in model.parameters()]))
    torch.testing.assert_close(*results, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("LEAGLE_ASCEND_VECTOR_LOSS") != "1",
    reason="Opt in after building the dav-2201 library",
)
@pytest.mark.parametrize(
    ("rows", "vocab", "width"),
    [
        (1, 151936, 2560),
        (17, 151936, 2560),
        (512, 151936, 2560),
        (9, 63, 128),
        (9, 65, 128),
        (9, 257, 128),
        (9, 6401, 128),
        (9, 7681, 128),
        (41, 32000, 768),
        (17, 128257, 4096),
        (39, 256000, 1024),
        (511, 32001, 128),
        (513, 32001, 128),
        (1024, 32000, 256),
        (2049, 6401, 128),
    ],
)
def test_vector_matches_eager_on_ascend(rows, vocab, width):
    pytest.importorskip("torch_npu")
    npu = torch.get_device_module("npu")
    if (
        not npu.is_available()
        or ascend_loss._vector_cores(npu, npu.current_device()) is None
    ):
        pytest.skip("Requires a compatible Ascend A2 or A3 NPU")
    torch.manual_seed(512)
    w = torch.randn(vocab, width, device="npu", dtype=torch.bfloat16) * 0.02
    h = torch.randn(1, rows, width, device="npu", requires_grad=True)
    scores = torch.randn(1, 11, vocab, device="npu", dtype=torch.bfloat16)
    p = scores.softmax(-1, dtype=torch.float32)
    ids = scores.argmax(-1)
    # Reach the last label in a partial BF16 block and exercise ignore_index.
    ids[0, 0] = vocab - 1
    ids[0, 1] = -100
    slots = torch.arange(rows, device="npu") % p.shape[1]
    config = resolve_training_loss('{"tv":0.9,"ce":0.1}', loss_implementation="eager")
    obj = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(leagle_block_size=1)),
        draft_weight=w,
        teacher_cache=SimpleNamespace(probs=p, ids=ids),
        checkpoint_chunks=True,
        collect_metrics=True,
        candidate_loss=None,
        shared_normalization=False,
        down_weight=None,
        loss_config=config,
    )
    plan = TeacherLookupPlan(rows, slots)
    with torch.autocast("npu", dtype=torch.bfloat16):
        logits = torch.nn.functional.linear(h.bfloat16(), w)
        expected, overlap = cached_terms(
            logits, p[:, slots], ids[:, slots], config, True
        )
        result = ascend_loss.try_vector_loss(obj, h, plan, None)
    assert result is not None
    actual, pred, target, acceptance, _ = result
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=2e-6)
    torch.testing.assert_close(actual[1].float(), expected[1].float(), rtol=0, atol=0)
    torch.testing.assert_close(pred, logits.argmax(-1))
    torch.testing.assert_close(target, ids[:, slots])
    torch.testing.assert_close(acceptance, overlap, rtol=0, atol=2e-6)
    scales = tuple(torch.randn_like(x) / rows for x in expected)
    (reference,) = torch.autograd.grad(expected, h, scales)
    (gradient,) = torch.autograd.grad(actual, h, scales)
    assert (gradient - reference).norm() <= 1e-7 + 0.001 * reference.norm()
