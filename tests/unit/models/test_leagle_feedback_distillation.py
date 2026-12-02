"""Feedback labels, trajectory boundaries, and reuse of the trained output head."""

import copy

import pytest
import torch
from torch.nn import functional

from speculators.models.leagle.candidate_training import (
    CandidateOnlyObjective,
    prepare_candidate_training,
)
from speculators.models.leagle.latent_feedback import FeedbackDistillation

from .test_leagle import make_model
from .test_leagle_optimizations import run
from .test_leagle_training_diagnostics import packed_batch


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(336)
    torch.set_num_threads(1)


@pytest.mark.parametrize("top_k", [1, 3])
@pytest.mark.parametrize("sampled", [False, True])
def test_feedback_supervises_valid_transitions_with_detached_mapped_tokens(
    top_k, sampled
):
    model = make_model(layers=1, loops=1, reduced=True)
    model.configure_latent_feedback("distilled", 4)
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, -1]])
    mask = torch.tensor([[1, 1, 1, 0, 1, 1, 0]])
    anchors = torch.tensor([0, 1, 3, 4, 6]) if sampled else None
    width = len(anchors) if sampled else docs.shape[1]
    objective = FeedbackDistillation(
        model, docs, mask, anchors, top_k=top_k, weight=0.7, decay=0.5, chunk_size=2
    )
    states = [torch.randn(1, width, 16, requires_grad=True) for _ in range(2)]
    estimates = [state.detach().clone().requires_grad_(True) for state in states]
    scores = [torch.randn(1, width, 12, requires_grad=True) for _ in states]
    reference = torch.tensor(0.0)
    total = 0
    for step, (hidden, estimate, logits) in enumerate(
        zip(states, estimates, scores, strict=True)
    ):
        objective.register(estimate)
        objective.add(step, hidden, logits)
        errors = []
        for row, anchor in enumerate(anchors.tolist() if sampled else range(width)):
            current, following = anchor + step, anchor + step + 1
            if not (
                following < docs.shape[1]
                and docs[0, anchor] == docs[0, following]
                and mask[0, anchor]
                and mask[0, current]
                and mask[0, following]
            ):
                continue
            with torch.no_grad():
                values, ids = logits[0, row].topk(top_k)
                embeddings = model.embed_norm(model.embed_tokens(2 * ids))
                projected = functional.linear(embeddings, model.input_fc.weight[:, :16])
                target = (projected * values.softmax(0)[:, None]).sum(0)
            errors.append((estimate[0, row] - target).square().mean())
        reference = reference + 0.5**step * torch.stack(errors).mean()
        total += len(errors)
    _, loss, counts = objective.finish(([], torch.tensor(0.3), {}))
    torch.testing.assert_close(loss, 0.3 + 0.7 * reference)
    assert counts["latent_feedback_mse_total"].item() == total
    loss.backward()
    assert all(state.grad is None for state in states + scores)
    assert all(value.grad is not None for value in estimates)
    assert model.input_fc.weight.grad is None
    assert model.embed_norm.weight.grad is None


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"leagle_masked_head": True, "leagle_teacher_cache": True},
        {"leagle_teacher_cache": True},
        {"leagle_stream_main_loss": True},
    ],
)
@pytest.mark.parametrize("low_rank", [False, True])
def test_feedback_reuses_chunk_readouts_and_matches_dense_gradients(
    options, low_rank, monkeypatch
):
    model = make_model(
        layers=1,
        loops=1,
        attention="sdpa",
        reduced=True,
        candidate_head=low_rank,
        candidate_rerank=not low_rank,
    )
    model.config.latent_rollout = True
    model.configure_latent_feedback("distilled", 4)
    with torch.no_grad():
        model.feedback_mlp.up_proj.weight.normal_(std=0.1)
    inputs = packed_batch()
    flags = {"leagle_feedback_top_k": 3, "return_predictions": False}
    if low_rank and "leagle_stream_main_loss" in options:
        with pytest.raises(ValueError, match="Streaming main loss requires frozen"):
            run(model, inputs, {**flags, **options}, "ce")
        return
    expected = run(copy.deepcopy(model), inputs, flags, "ce")

    def no_fallback(*_args, **_kwargs):
        pytest.fail(
            "Chunked feedback labels must come from the existing draft projection"
        )

    monkeypatch.setattr(FeedbackDistillation, "add", no_fallback)
    result = run(
        model,
        inputs,
        dict(flags, leagle_chunked_loss=True, leagle_loss_chunk_size=3, **options),
        "ce",
    )
    assert result[2]["latent_feedback_mse_total"] > 0
    torch.testing.assert_close(result, expected, atol=3e-5, rtol=5e-4)


@pytest.mark.parametrize("empty", [False, True])
def test_no_feedback_supervision_still_connects_all_mlp_parameters(empty):
    model = make_model(layers=1, loops=1)
    model.configure_latent_feedback("distilled", 4)
    docs = torch.zeros(1, 2, dtype=torch.long)
    mask = torch.zeros_like(docs)
    objective = FeedbackDistillation(
        model, docs, mask, None, top_k=1, weight=1.0, decay=1.0, chunk_size=2
    )
    if empty:
        output = model.feedback_mlp(torch.randn(1, 2, 16))
        assert torch.count_nonzero(output) == 0
        objective.register(output)
        objective.add(0, output)
    _, loss, counts = objective.finish(([], torch.tensor(2.0), {}))
    assert loss.item() == 2.0
    assert counts["latent_feedback_mse_total"] == 0
    loss.backward()
    assert all(
        parameter.grad is not None and not parameter.grad.any()
        for parameter in model.feedback_mlp.parameters()
    )


@pytest.mark.parametrize(
    "options", [{}, {"leagle_chunked_loss": True}, {"leagle_masked_head": True}]
)
@pytest.mark.parametrize("all_padding", [False, True])
def test_uncapped_short_pack_does_not_train_beyond_its_end(options, all_padding):
    model = make_model(layers=1, loops=1, attention="sdpa")
    model.configure_latent_feedback("distilled", 4)
    inputs = {key: value[:, :2].clone() for key, value in packed_batch().items()}
    inputs["document_ids"].fill_(-1 if all_padding else 0)
    inputs["loss_mask"].fill_(0 if all_padding else 1)
    _, loss, metrics, gradients = run(
        model, inputs, {"max_anchors": 0, "leagle_loss_chunk_size": 2, **options}, "ce"
    )
    assert loss.isfinite()
    assert metrics["latent_feedback_mse_total"].item() == (0 if all_padding else 1)
    assert "feedback_mlp.up_proj.weight" in gradients


@pytest.mark.parametrize("bf16", [False, True])
def test_candidate_feedback_shares_one_teacher_projection_per_chunk(bf16, monkeypatch):
    model = make_model(layers=1, loops=1, attention="sdpa", reduced=True)
    model.configure_latent_feedback("distilled", 4)
    with torch.no_grad():
        model.feedback_mlp.up_proj.weight.normal_(std=0.1)
    model.config.candidate_head = True
    prepare_candidate_training(model, initialization="random")
    reference = copy.deepcopy(model)
    disabled = copy.deepcopy(model)
    inputs = packed_batch()
    base_flags = {"leagle_feedback_top_k": 3, "return_predictions": False}
    calls = []
    weights = {item.lm_head.weight.data_ptr() for item in (model, reference, disabled)}
    project = functional.linear

    def capture(values, weight, *args, **kwargs):
        if weight.data_ptr() in weights:
            calls.append(values.numel() // values.shape[-1])
        return project(values, weight, *args, **kwargs)

    monkeypatch.setattr(functional, "linear", capture)
    run(
        disabled,
        inputs,
        {**base_flags, "leagle_feedback_loss_weight": 0.0},
        "ce",
        bf16=bf16,
    )
    candidate_rows = calls.copy()
    calls.clear()
    actual = run(model, inputs, base_flags, "ce", bf16=bf16)
    assert calls == candidate_rows
    assert max(calls) <= model.config.candidate_head_chunk_size
    assert actual[3]["feedback_mlp.up_proj.weight"].abs().max() > 0

    initialize = CandidateOnlyObjective.__init__

    def force_separate_feedback(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        self.share_feedback_teacher = False

    monkeypatch.setattr(CandidateOnlyObjective, "__init__", force_separate_feedback)
    calls.clear()
    expected = run(reference, inputs, base_flags, "ce", bf16=bf16)
    assert sum(calls) > sum(candidate_rows)
    torch.testing.assert_close(actual, expected, rtol=0.01 if bf16 else 1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "options",
    [{"candidate_head_train_stride": 3}, {"leagle_candidate_backward_recompute": True}],
)
def test_stage_two_fallback_preserves_all_feedback_transitions(options):
    model = make_model(layers=1, loops=1, attention="sdpa")
    model.configure_latent_feedback("distilled", 4)
    model.config.candidate_head = True
    prepare_candidate_training(model, initialization="random")
    inputs = packed_batch()
    flags = {"return_predictions": False}
    _, _, expected, reference_grads = run(copy.deepcopy(model), inputs, flags, "ce")
    _, _, actual, grads = run(model, inputs, {**flags, **options}, "ce")
    for name in ("latent_feedback_mse_sum", "latent_feedback_mse_total"):
        torch.testing.assert_close(actual[name], expected[name])
    for name in ("feedback_mlp.down_proj.weight", "feedback_mlp.up_proj.weight"):
        torch.testing.assert_close(grads[name], reference_grads[name])
