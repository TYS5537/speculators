"""Integration tests for draft model forward passes with real weights.

Covers DSpark and LEagle models with shared parametrized tests
for training, multi-batch, and vocab boundary scenarios, plus model-specific
parameter variation tests.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec

from speculators.losses import resolve_loss_config
from speculators.losses.eager import tv_loss
from speculators.models.eagle3.data import shift_batch
from tests.conftest import requires_cuda
from tests.integration.conftest import (
    HIDDEN_SIZE,
    VOCAB_SIZE,
    make_batch,
    make_dspark_model,
    make_leagle_model,
    make_sample,
)

MAX_LEN = 128
HIDDEN_MULTIPLIER = 3
LOSS_MASK_CASES = ["all", "none", "random", "alternating"]

SAMPLE_CONFIGS = [
    pytest.param([128], id="single_sample"),
    pytest.param([64, 64], id="two_equal"),
    pytest.param([32, 96], id="two_unequal"),
    pytest.param([8] * 20, id="twenty_tiny"),
]

MULTI_BATCH_CONFIGS: list[list[int]] = [
    [16, 16, 8, 10, 15, 12],
    [32, 32, 32],
    [64, 64],
    [32, 3, 17],
    [128],
    [16],
    [],
]

# ---------------------------------------------------------------------------
# Model specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable[..., Any]
    forward_kwargs: dict[str, Any] = field(default_factory=dict)
    hidden_size: int = HIDDEN_SIZE
    hidden_multiplier: int = HIDDEN_MULTIPLIER
    batch_factory: Callable[..., Any] = make_batch


DSPARK_SPEC = ModelSpec(
    name="dspark", factory=make_dspark_model, forward_kwargs={"max_anchors": 8}
)
LEAGLE_SPEC = ModelSpec(
    name="leagle", factory=make_leagle_model, forward_kwargs={"ttt_steps": 2}
)
ALL_SPECS = [
    pytest.param(DSPARK_SPEC, id="dspark"),
    pytest.param(LEAGLE_SPEC, id="leagle"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_samples(
    seq_lengths: list[int],
    loss_mask_pattern: str = "all",
    vocab_size: int = VOCAB_SIZE,
    hidden_size: int = HIDDEN_SIZE,
    hidden_multiplier: int = HIDDEN_MULTIPLIER,
    boundary_token_ids: list[int] | None = None,
) -> list[dict[str, torch.Tensor]]:
    return [
        make_sample(
            seq_len=sl,
            hidden_size=hidden_size,
            hidden_multiplier=hidden_multiplier,
            vocab_size=vocab_size,
            loss_mask_pattern=loss_mask_pattern,
            include_verifier_states=True,
            boundary_token_ids=boundary_token_ids,
        )
        for sl in seq_lengths
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=ALL_SPECS)
def model_and_spec(request):
    spec: ModelSpec = request.param
    model = spec.factory()
    yield model, spec
    del model
    torch.cuda.empty_cache()


@pytest.fixture
def draft_vocab_model(request):
    spec: ModelSpec = request.param
    model = spec.factory(draft_vocab_size=32)
    t2d = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    t2d[:32] = True
    d2t = torch.zeros(32, dtype=torch.long)
    model.load_vocab_mappings(t2d.to("cuda"), d2t.to("cuda"))
    yield model, spec
    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Shared tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", ALL_SPECS)
@pytest.mark.parametrize("teacher_compression", ["bf16", "fp8"])
def test_speczip_training_step_cpu(spec, teacher_compression):
    """Round-trip a held-out sequence before alignment, collation and loss."""
    rng = torch.Generator().manual_seed(32)
    data = torch.randn(
        512, HIDDEN_MULTIPLIER + 1, HIDDEN_SIZE, dtype=torch.bfloat16, generator=rng
    )
    codec = SpecZipCodec.fit(
        lambda: [data[:400]], ratio=16, teacher_compression=teacher_compression
    )
    sample = _make_samples([48])[0]
    raw = {"token_ids": sample["input_ids"], "hidden_states": data[400:448]}
    restored = codec.decode(codec.encode(raw))["hidden_states"]
    assert restored.dtype == torch.bfloat16
    assert torch.equal(restored[:, -1], raw["hidden_states"][:, -1]) == (
        teacher_compression == "bf16"
    )
    sample["hidden_states"] = restored[:, :-1].flatten(1)
    sample["verifier_last_hidden_states"] = restored[:, -1]
    batch = make_batch(
        samples=[sample],
        max_len=48,
        hidden_size=HIDDEN_SIZE,
        preprocess=shift_batch if spec.name == "leagle" else None,
        device="cpu",
    )
    model = spec.factory(device="cpu", draft_attn_impl="sdpa")
    _, loss, _ = model(
        **batch,
        **spec.forward_kwargs,
        loss_config=resolve_loss_config('{"ce": 0.1, "tv": 0.9}', "eager"),
        tv_loss_fn=tv_loss,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert any(g.abs().max() > 0 for g in grads)
    assert all(g.isfinite().all() for g in grads)


@requires_cuda
class TestTraining:
    """Forward + backward pass across all models."""

    @pytest.mark.parametrize("seq_lengths", SAMPLE_CONFIGS)
    @pytest.mark.parametrize("loss_mask_pattern", LOSS_MASK_CASES)
    def test_forward_backward(self, model_and_spec, seq_lengths, loss_mask_pattern):
        model, spec = model_and_spec
        samples = _make_samples(
            seq_lengths,
            loss_mask_pattern=loss_mask_pattern,
            hidden_size=spec.hidden_size,
            hidden_multiplier=spec.hidden_multiplier,
        )
        batch = spec.batch_factory(
            max_len=MAX_LEN, samples=samples, hidden_size=spec.hidden_size
        )
        draft_tokens, loss, metrics = model(**batch, **spec.forward_kwargs)

        assert loss.isfinite(), f"Loss is not finite: {loss.item()}"
        assert "loss_sum" in metrics
        assert "loss_total" in metrics
        loss.backward()


@requires_cuda
class TestMultiBatch:
    """Run multiple batches back-to-back to test statefulness and cache clearing."""

    def test_varying_batches(self, model_and_spec):
        model, spec = model_and_spec
        torch.compiler.reset()
        for seq_lengths in MULTI_BATCH_CONFIGS:
            samples = _make_samples(
                seq_lengths,
                hidden_size=spec.hidden_size,
                hidden_multiplier=spec.hidden_multiplier,
            )
            batch = spec.batch_factory(
                max_len=MAX_LEN, samples=samples, hidden_size=spec.hidden_size
            )
            draft_tokens, loss, metrics = model(**batch, **spec.forward_kwargs)
            assert loss.isfinite(), f"Loss not finite for seq_lengths={seq_lengths}"
            loss.backward()

    def test_varying_loss_masks_across_batches(self, model_and_spec):
        model, spec = model_and_spec
        torch.compiler.reset()
        for pattern in LOSS_MASK_CASES:
            samples = _make_samples(
                [64, 64],
                loss_mask_pattern=pattern,
                hidden_size=spec.hidden_size,
                hidden_multiplier=spec.hidden_multiplier,
            )
            batch = spec.batch_factory(
                max_len=MAX_LEN, samples=samples, hidden_size=spec.hidden_size
            )
            draft_tokens, loss, metrics = model(**batch, **spec.forward_kwargs)
            assert loss.isfinite(), f"Loss not finite for loss_mask_pattern={pattern}"
            loss.backward()


@requires_cuda
class TestVocabBoundary:
    """Tests with draft vocab mapping."""

    @pytest.mark.parametrize("draft_vocab_model", ALL_SPECS, indirect=True)
    def test_boundary_tokens(self, draft_vocab_model):
        model, spec = draft_vocab_model
        samples = _make_samples([128], vocab_size=32, boundary_token_ids=[0, 31])
        batch = make_batch(max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE)
        draft_tokens, loss, metrics = model(**batch, **spec.forward_kwargs)

        assert loss.isfinite()
        loss.backward()


# ---------------------------------------------------------------------------
# Model-specific parameter tests
# ---------------------------------------------------------------------------


@requires_cuda
class TestDSparkParams:
    @pytest.mark.parametrize("block_size", [2, 4, 8])
    def test_varying_block_size(self, block_size):
        model = make_dspark_model(block_size=block_size)
        samples = _make_samples([128])
        batch = make_batch(max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE)
        draft_tokens, loss, metrics = model(**batch, max_anchors=4)

        assert loss.isfinite()
        loss.backward()

    @pytest.mark.parametrize("max_anchors", [2, 8, 16])
    def test_varying_max_anchors(self, max_anchors):
        model = make_dspark_model()
        samples = _make_samples([128])
        batch = make_batch(max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE)
        draft_tokens, loss, metrics = model(**batch, max_anchors=max_anchors)

        assert loss.isfinite()
        loss.backward()

    @pytest.mark.parametrize("draft_attn_impl", ["sdpa", "eager"])
    @pytest.mark.parametrize("seq_lengths", SAMPLE_CONFIGS)
    def test_attention_backend(self, draft_attn_impl, seq_lengths):
        model = make_dspark_model(draft_attn_impl=draft_attn_impl)
        samples = _make_samples(seq_lengths)
        batch = make_batch(max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE)
        draft_tokens, loss, metrics = model(**batch, max_anchors=8)

        assert loss.isfinite()
        loss.backward()

    ATTN_BACKENDS = ["simple_flex_attention", "sdpa", "eager"]

    @pytest.mark.parametrize("seq_lengths", SAMPLE_CONFIGS)
    def test_attention_backends_match(self, seq_lengths):
        """All attention backends produce equivalent outputs for the same input."""
        samples = _make_samples(seq_lengths)

        results = {}
        for backend in self.ATTN_BACKENDS:
            torch.manual_seed(0)
            model = make_dspark_model(draft_attn_impl=backend)
            batch = make_batch(
                max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE
            )
            _, loss, _ = model(**batch, max_anchors=8)
            results[backend] = loss.detach().cpu()
            del model
            torch.cuda.empty_cache()

        ref_backend = self.ATTN_BACKENDS[0]
        for backend in self.ATTN_BACKENDS[1:]:
            torch.testing.assert_close(
                results[backend],
                results[ref_backend],
                atol=1e-3,
                rtol=1e-3,
                msg=f"{backend} loss diverges from {ref_backend}",
            )


@requires_cuda
class TestLEagleParams:
    @pytest.mark.parametrize("ttt_steps", [1, 3, 5])
    def test_varying_ttt_steps(self, ttt_steps):
        model = make_leagle_model()
        samples = _make_samples([128])
        batch = make_batch(max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE)
        draft_tokens, loss, metrics = model(**batch, ttt_steps=ttt_steps)

        assert len(draft_tokens) == ttt_steps
        for dt in draft_tokens:
            assert dt.shape == (1, MAX_LEN)
            assert dt.dtype == torch.long
        assert loss.isfinite()
        loss.backward()

    @pytest.mark.parametrize("draft_attn_impl", ["sdpa", "eager"])
    @pytest.mark.parametrize("seq_lengths", SAMPLE_CONFIGS)
    def test_attention_backend(self, draft_attn_impl, seq_lengths):
        model = make_leagle_model(draft_attn_impl=draft_attn_impl)
        samples = _make_samples(seq_lengths)
        batch = make_batch(max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE)
        draft_tokens, loss, metrics = model(**batch, ttt_steps=2)

        assert loss.isfinite()
        loss.backward()

    ATTN_BACKENDS = ["simple_flex_attention", "sdpa", "eager"]

    @pytest.mark.parametrize("seq_lengths", SAMPLE_CONFIGS)
    def test_attention_backends_match(self, seq_lengths):
        """All attention backends produce equivalent outputs for the same input."""
        samples = _make_samples(seq_lengths)

        results = {}
        for backend in self.ATTN_BACKENDS:
            torch.manual_seed(0)
            model = make_leagle_model(draft_attn_impl=backend)
            batch = make_batch(
                max_len=MAX_LEN, samples=samples, hidden_size=HIDDEN_SIZE
            )
            _, loss, _ = model(**batch, ttt_steps=2)
            results[backend] = loss.detach().cpu()
            del model
            torch.cuda.empty_cache()

        ref_backend = self.ATTN_BACKENDS[0]
        for backend in self.ATTN_BACKENDS[1:]:
            torch.testing.assert_close(
                results[backend],
                results[ref_backend],
                atol=1e-3,
                rtol=1e-3,
                msg=f"{backend} loss diverges from {ref_backend}",
            )
