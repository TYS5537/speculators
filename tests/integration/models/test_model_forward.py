"""Integration tests for draft model forward passes with real weights.

Covers DSpark and LEagle models with shared parametrized tests
for training, multi-batch, and vocab boundary scenarios, plus model-specific
parameter variation tests.
"""

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from datasets import Dataset
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.topk_projection import TopKProjector
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3ForCausalLM

from hs_connectors import SpecZipTransfer
from scripts.evaluate import dspark_offline_eval
from scripts.launch_vllm import _eval_draft_options
from speculators import SpeculatorModel, SpeculatorModelConfig
from speculators.losses import resolve_loss_config
from speculators.losses.eager import tv_loss
from speculators.models.eagle3.data import shift_batch
from speculators.models.sparse_teacher import SparseTeacher
from speculators.train import data as training_data
from speculators.train.checkpointer import SingleGPUCheckpointer
from tests.conftest import requires_cuda
from tests.integration.conftest import (
    HIDDEN_SIZE,
    TINY_QWEN3_CONFIG,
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


@torch.inference_mode()
def _greedy_draft(model, target, ids, states):
    """Propose from ordinary target features, without a teacher or a codec."""
    model.eval()
    if model.config.speculators_model_type == "leagle":
        tokens, scores = model.propose(states, ids[:, -1:], num_tokens=2)
        assert torch.isfinite(scores).all()
        return tokens
    runner = dspark_offline_eval.DSparkOfflineRunner(
        target, model, None, SimpleNamespace(temperature=0.0, spec_tokens=2)
    )
    proposal = runner._propose(
        context=SimpleNamespace(target_hidden_states=states),
        output_ids=ids,
        position_ids=None,
        start=states.shape[1],
    )
    return proposal.verify_input_ids[:, 1:]


@pytest.mark.parametrize("spec", ALL_SPECS)
@pytest.mark.parametrize("teacher_compression", ["bf16", "fp8", "topk"])
def test_speczip_training_step_cpu(spec, teacher_compression, tmp_path, monkeypatch):
    """Train with packed HS, discard the cache, reload and draft from raw HS."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dspark_offline_eval, "torch", torch)
    rng = torch.Generator().manual_seed(32)
    data = torch.randn(
        512, HIDDEN_MULTIPLIER + 1, HIDDEN_SIZE, dtype=torch.bfloat16, generator=rng
    )
    target = Qwen3ForCausalLM(copy.deepcopy(TINY_QWEN3_CONFIG)).bfloat16().eval()
    target.save_pretrained(tmp_path / "target")
    sparse = teacher_compression == "topk"
    projector = TopKProjector.from_pretrained(tmp_path / "target") if sparse else None
    codec = SpecZipCodec.fit(
        lambda: [data[:400]],
        ratio=16,
        teacher_compression=teacher_compression,
        teacher_vocab_size=VOCAB_SIZE if sparse else 0,
    )
    sample = _make_samples([48])[0]
    raw = {"token_ids": sample["input_ids"], "hidden_states": data[400:448]}
    with TemporaryDirectory(dir=tmp_path) as folder:
        cache = Path(folder)
        codec.save(cache / "speczip.safetensors")
        save_file(
            codec.encode(raw, teacher_projector=projector), cache / "hs_0.safetensors"
        )
        rows = Dataset.from_dict(
            {
                "input_ids": [sample["input_ids"].tolist()],
                "loss_mask": [sample["loss_mask"].tolist()],
                "seq_len": [48],
            }
        ).with_format("torch")
        monkeypatch.setattr(training_data, "load_from_disk", lambda _: rows)
        sample = training_data.ArrowDataset(
            max_len=48,
            datapath=tmp_path,
            transfer=SpecZipTransfer(cache),
            on_missing="raise",
            pretokenized_text_only=spec.name == "dspark",
        )[0]
    del codec, projector
    assert sample["hidden_states"].dtype == torch.bfloat16
    assert sample["hidden_states"].shape == (48, HIDDEN_MULTIPLIER * HIDDEN_SIZE)
    teacher = sample["verifier_last_hidden_states"]
    if sparse:
        assert isinstance(teacher, SparseTeacher)
        with torch.no_grad():
            ids = target.lm_head(target.model.norm(data[400:448, -1])).argmax(-1)
        assert torch.equal(teacher.target_ids[0], ids)
    else:
        assert torch.equal(teacher, raw["hidden_states"][:, -1]) == (
            teacher_compression == "bf16"
        )
    batch = make_batch(
        samples=[sample],
        max_len=48,
        hidden_size=HIDDEN_SIZE,
        preprocess=shift_batch if spec.name == "leagle" else None,
        device="cpu",
    )
    model = spec.factory(device="cpu", draft_attn_impl="sdpa")
    model.config.speculators_config.verifier.name_or_path = "./target"
    model._load_verifier_weights(overwrite_embed_tokens=True, overwrite_lm_head=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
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
    optimizer.step()

    root = tmp_path / "checkpoints"
    SingleGPUCheckpointer(root).save_checkpoint(model, optimizer, epoch=1)
    checkpoint = root / "1"
    config_text = (checkpoint / "config.json").read_text(encoding="utf-8")
    assert "speczip" not in config_text.lower()
    assert json.loads(config_text)["speculators_model_type"] == spec.name
    assert not (checkpoint / "speczip.safetensors").exists()
    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
        keys = weights.keys()
        assert not any("speczip" in key.lower() for key in keys)
    if spec.name == "dspark":
        args = SimpleNamespace(
            spec_model=checkpoint, spec_method=None, spec_tokens=None
        )
        assert _eval_draft_options(args, []) == ("dspark", model.block_size)
    config = SpeculatorModelConfig.from_pretrained(checkpoint)
    config.transformer_layer_config._attn_implementation = "sdpa"
    reloaded = SpeculatorModel.from_pretrained(
        checkpoint, config=config, local_files_only=True, dtype=torch.bfloat16
    )
    # The factory casts non-persistent RoPE buffers too. Match that policy
    # before comparing greedy proposals near a logit tie.
    reloaded.to(dtype=model.dtype)
    assert type(reloaded) is type(model)
    assert reloaded.target_layer_ids == model.target_layer_ids
    assert reloaded.fc.in_features == HIDDEN_MULTIPLIER * HIDDEN_SIZE
    torch.testing.assert_close(reloaded.fc.weight, model.fc.weight, rtol=0, atol=0)

    ids = torch.arange(9).unsqueeze(0)
    with torch.inference_mode():
        outputs = target(ids[:, :-1], output_hidden_states=True, use_cache=False)
        states = torch.cat(
            [outputs.hidden_states[i] for i in model.target_layer_ids], -1
        )
    expected = _greedy_draft(model, target, ids, states)
    assert expected.shape == (1, 2)
    assert torch.equal(_greedy_draft(reloaded, target, ids, states), expected)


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
