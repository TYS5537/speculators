"""Contracts for the optional LEAGLE Ascend C loss."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from speculators.models.leagle import ascend_loss
from speculators.models.leagle.output_head import project_output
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


@pytest.fixture
def build_env(tmp_path, monkeypatch):
    sources = tmp_path / "source tree"
    sources.mkdir()
    for name in ("build.sh", "stream.asc", "layout.h"):
        (sources / name).write_bytes(name.encode())
    manual = sources / "leagle_vector.so"
    cache = tmp_path / "cache"
    monkeypatch.setattr(ascend_loss, "_LIBRARY", manual)
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    monkeypatch.setattr(ascend_loss, "which", lambda name: name)

    launch = Mock()

    def load(path):
        tag = Path(path).read_text()
        if tag == "broken":
            raise OSError("invalid ELF header")
        return SimpleNamespace(
            launch_native_v2=launch,
            leagle_spec=ascend_loss._SPEC.__getitem__,
            leagle_gate_bytes_v2=ascend_loss._mask_bytes,
            **{tag: True},
        )

    def compile_loss(args, *, check):
        assert check
        assert args[:2] == ["bash", str(sources / "build.sh")]
        Path(args[2]).write_bytes(ascend_loss._build_tag(tmp_path).encode())

    compiler = Mock(side_effect=compile_loss)
    monkeypatch.setattr(ascend_loss, "CDLL", load)
    monkeypatch.setattr(ascend_loss, "run", compiler)
    return SimpleNamespace(
        manual=manual,
        cache=cache,
        launch=launch,
        compiler=compiler,
        tag=ascend_loss._build_tag(tmp_path).encode(),
    )


def test_manual_library_needs_no_compiler(build_env, monkeypatch):
    monkeypatch.delenv("ASCEND_HOME_PATH")
    build_env.manual.write_bytes(build_env.tag)
    assert ascend_loss._load_or_build() is not None
    build_env.compiler.assert_not_called()
    assert not build_env.cache.exists()


def test_concurrent_build_and_reuse(build_env, monkeypatch):
    with ThreadPoolExecutor(max_workers=4) as pool:
        loads = [pool.submit(ascend_loss._load_or_build) for _ in range(4)]
        assert all(load.result() is not None for load in loads)
    monkeypatch.setattr(ascend_loss, "which", lambda _: None)
    monkeypatch.setattr(ascend_loss, "FileLock", Mock(side_effect=AssertionError))
    assert ascend_loss._load_or_build() is not None
    build_env.compiler.assert_called_once()
    assert not build_env.manual.exists()


@pytest.mark.parametrize("name", ["stream.asc", "layout.h", "build.sh"])
def test_rebuild_after_source_change(build_env, name):
    ascend_loss._load_or_build()
    source = build_env.manual.with_name(name)
    old_time = source.stat().st_mtime_ns
    source.write_bytes(b"changed")
    os.utime(source, ns=(old_time, old_time))
    assert ascend_loss._load_or_build() is not None
    assert build_env.compiler.call_count == 2


@pytest.mark.parametrize("name", ["layout.h", "version.cfg"])
def test_stale_and_corrupt_libraries_rebuilt_before_launch(build_env, tmp_path, name):
    inputs = tmp_path if name == "version.cfg" else build_env.manual.parent
    (inputs / name).write_bytes(b"changed")
    # An old binary copied *after* the inputs changed still has the old tag.
    build_env.manual.write_bytes(build_env.tag)
    assert ascend_loss._load_or_build() is not None
    (cached,) = build_env.cache.rglob("*.so")
    cached.write_bytes(b"broken")
    assert ascend_loss._load_or_build() is not None
    assert cached.read_bytes() == ascend_loss._build_tag(tmp_path).encode()
    assert build_env.manual.read_bytes() == build_env.tag
    build_env.launch.assert_not_called()
    assert build_env.compiler.call_count == 2


@pytest.mark.parametrize("failed", [False, True])
def test_bad_build_is_never_published(build_env, failed):
    def bad_build(args, *, check):
        Path(args[2]).write_bytes(b"incomplete")
        if failed:
            raise subprocess.CalledProcessError(1, args)

    build_env.compiler.side_effect = bad_build
    with pytest.raises(RuntimeError, match="Failed to build|Incompatible"):
        ascend_loss._load_or_build()
    assert not list(build_env.cache.rglob("*.so"))
    build_env.launch.assert_not_called()


def test_missing_toolchain_on_cache_miss(build_env, monkeypatch):
    monkeypatch.setattr(ascend_loss, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="bisheng"):
        ascend_loss._load_or_build()
    build_env.compiler.assert_not_called()


def test_disabled_on_npu_avoids_loader(monkeypatch):
    monkeypatch.delenv("LEAGLE_ASCEND_VECTOR_LOSS", raising=False)
    monkeypatch.setattr(ascend_loss, "_load", Mock(side_effect=AssertionError))
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"))
    obj = SimpleNamespace(teacher_cache=None)
    assert ascend_loss.try_vector_loss(obj, hidden, None, None) is None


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_trainable_low_rank_layout(dtype):
    with torch.device("meta"):
        h = torch.empty(1, 3072, 2560)
        down = torch.empty(320, 2560, dtype=dtype, requires_grad=True)
        up = torch.empty(151936, 320, dtype=dtype, requires_grad=True)
        p = torch.empty(1, 3000, 151936)
        slots = torch.empty(3072, dtype=torch.long)
        ids = torch.empty(1, 3000, dtype=torch.long)
        supported = ascend_loss._supported_inputs
        assert supported(h, up, p, slots, ids, down)
        assert not supported(h, up, p, slots, ids)
        assert not supported(h, up, p, slots, ids, down[:-1])
        assert not supported(h, up, p, slots, ids, down.half())
        assert not supported(h, up.half(), p, slots, ids, down)
        assert not supported(h, up, p, slots, ids, down.t().contiguous().t())
        assert not supported(h, up.t().contiguous().t(), p, slots, ids, down)
        assert not supported(h, up, p, slots, ids, down.reshape(-1))


def test_device_cache_layout_rejects_blocked_pointers():
    check = ascend_loss._dense_cache_layout
    ops = SimpleNamespace(get_npu_format=lambda t: t)
    assert check(ops, "ND", "NCHW", "ND")
    for i in range(3):
        formats = ["ND"] * 3
        formats[i] = "FRACTAL_NZ"
        assert not check(ops, *formats)
    assert not check(SimpleNamespace(), "ND")


@pytest.mark.parametrize("cache", [True, False])
def test_low_rank_backward_replays_only_up_projection(monkeypatch, cache):
    # Stand in for the device kernel with a known dLogits. Real autograd runs
    # both linears and accumulates gradients through two differently sized chunks.
    npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=1))
    monkeypatch.setattr(torch, "get_device_module", lambda _: npu)
    torch.manual_seed(320)
    hidden = torch.randn(1, 9, 16, requires_grad=True)
    down = torch.randn(4, 16, requires_grad=True)
    up = torch.randn(23, 4, requires_grad=True)
    objective = SimpleNamespace(
        down_weight=down, draft_weight=up, vector_up_weight=None
    )
    dz = {n: torch.randn(n, 23, dtype=torch.bfloat16) for n in (4, 5)}
    buffers = []
    calls = []

    def project(reduced, weight, _metrics=False):
        # The native backward overwrites its private log-probability buffer.
        calls.append(reduced.shape)
        logits = reduced[0] @ weight.t()
        buffers.append(logits)
        return logits, logits.float()[None], None

    def launch(_, ptr, *args):
        if args[-1] == 1:
            assert ptr == buffers[-1].data_ptr()
            buffers[-1].copy_(dz[args[-5]])

    monkeypatch.setattr(ascend_loss, "_project", project)
    lib = SimpleNamespace(launch_native_v2=launch)
    outputs, expected, scales, weights = [], [], [], []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        for h in hidden.split([4, 5], dim=1):
            x, w = ascend_loss._projection_inputs(objective, h)
            weights.append(w)
            n = x.shape[1]
            slots = torch.arange(n)
            ce, _, _ = ascend_loss._VectorLoss.apply(
                x, w, torch.empty(1, n, 23), slots, slots[None], False, (lib, 40)
            )
            outputs.append(ce)
            ref = project_output(h, up, down)
            expected.append(ref)
            scales.append(dz[n][None])
    assert (weights[0] is weights[1]) == cache
    inputs = (hidden, down, up)
    reference = torch.autograd.grad(expected, inputs, scales)
    actual = torch.autograd.grad(outputs, inputs, [torch.ones_like(t) for t in outputs])
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert len(calls) == 4
    assert all(shape[-1] == down.shape[0] for shape in calls)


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


_device_test = pytest.mark.skipif(
    os.environ.get("LEAGLE_ASCEND_VECTOR_LOSS") != "1",
    reason="Opt in to build and test the dav-2201 library",
)


@_device_test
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
    _compare_on_ascend(rows, vocab, width, None, torch.bfloat16)


@_device_test
@pytest.mark.parametrize(
    ("rows", "vocab", "width", "rank", "dtype"),
    [
        (513, 151936, 2560, 320, torch.float32),
        (17, 151936, 2560, 320, torch.bfloat16),
        (9, 257, 128, 32, torch.float32),
        (1025, 6401, 256, 64, torch.bfloat16),
        (3, 6419, 257, 65, torch.bfloat16),
        (41, 128257, 4096, 640, torch.float32),
        (769, 151936, 2560, 640, torch.bfloat16),
        (4097, 511, 1024, 64, torch.float32),
    ],
)
def test_trainable_head_on_ascend(rows, vocab, width, rank, dtype):
    _compare_on_ascend(rows, vocab, width, rank, dtype)


def _compare_on_ascend(rows, vocab, width, rank, dtype):
    pytest.importorskip("torch_npu")
    npu = torch.get_device_module("npu")
    if (
        not npu.is_available()
        or ascend_loss._vector_cores(npu, npu.current_device()) is None
    ):
        pytest.skip("Requires a compatible Ascend A2 or A3 NPU")
    torch.manual_seed(512)
    w = torch.randn(vocab, rank or width, device="npu", dtype=dtype) * 0.02
    h = torch.randn(1, rows, width, device="npu", requires_grad=True)
    down = None
    inputs: tuple[torch.Tensor, ...] = (h,)
    if rank is not None:
        down = torch.randn(rank, width, device="npu", dtype=dtype) * 0.02
        inputs = (h, down.requires_grad_(), w.requires_grad_())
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
        down_weight=down,
        vector_up_weight=None,
        loss_config=config,
    )
    plan = TeacherLookupPlan(rows, slots)
    with torch.autocast("npu", dtype=torch.bfloat16):
        logits = project_output(h.bfloat16(), w, down)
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
    references = torch.autograd.grad(expected, inputs, scales)
    gradients = torch.autograd.grad(actual, inputs, scales)
    for ref, grad in zip(references, gradients, strict=True):
        assert grad.dtype == ref.dtype
        assert (grad.float() - ref.float()).norm() <= 1e-7 + 0.001 * ref.float().norm()
