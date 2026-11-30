"""End-to-end contracts for sampled LEAGLE trajectories."""

import copy

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.models.leagle.training import sample_training_anchors

from .test_leagle import batch, forward_logits, make_model


def test_sampling_without_replacement_and_repeatable_validation():
    docs = torch.zeros(1, 30, dtype=torch.long)
    docs[:, 25:] = -1
    mask = torch.ones_like(docs)
    mask[:, ::3] = 0

    def sample(training):
        return sample_training_anchors(docs, mask, 5, training=training)

    torch.manual_seed(20)
    first, second = sample(True), sample(True)
    assert first.unique().numel() == 5
    assert (docs[0, first] >= 0).all()
    assert mask[0, first].all()
    assert not torch.equal(first, second)
    rng = torch.get_rng_state()
    torch.testing.assert_close(sample(False), sample(False))
    assert torch.equal(torch.get_rng_state(), rng)
    torch.manual_seed(20)
    torch.testing.assert_close(sample(True), first)
    eligible = ((docs >= 0) & mask.bool())[0].nonzero(as_tuple=True)[0]
    torch.testing.assert_close(
        sample_training_anchors(docs, mask, 50, training=True), eligible
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_sampled_recurrence_loss_and_gradients_match_full_rows(sparse):
    torch.manual_seed(204)
    torch.set_num_threads(1)
    model = make_model(attention="sdpa", window=4)
    reference = copy.deepcopy(model)
    inputs = batch(10)
    inputs["input_ids"] = torch.arange(10)[None]
    inputs["document_ids"] = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, -1]])
    inputs["position_ids"] = torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3, 4, 0]])
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 1, 0, 1, 1]], dtype=torch.bool)
    labels = torch.randn(1, 10, 16)
    loss_config = resolve_loss_config('{"ce":0.1,"tv":0.9}', implementation="eager")
    steps, decay = 5, 0.8
    full_logits, _ = forward_logits(
        reference, inputs, ttt_steps=steps, teacher_forcing=True
    )
    with torch.no_grad():
        teacher = reference.verifier_lm_head(reference.verifier_norm(labels))
    seen = []
    hook = model.embed_tokens.register_forward_pre_hook(
        lambda _m, args: seen.append(args[0][0].clone())
    )
    try:
        predictions, loss, metrics = model(
            **inputs,
            verifier_last_hidden_states=labels,
            loss_mask=mask,
            max_anchors=3,
            ttt_steps=steps,
            ttt_step_loss_decay=decay,
            loss_config=loss_config,
            leagle_reuse_training_kv=sparse,
            leagle_sparse_attention=sparse,
            leagle_masked_head=sparse,
            leagle_attn_chunk_size=2,
            leagle_loss_chunk_size=2,
        )
    finally:
        hook.remove()
    anchors = seen[0]
    assert anchors.unique().numel() == 3
    expected = torch.zeros(())
    docs = inputs["document_ids"][0]
    for step in range(steps):
        target_positions = anchors + step
        target_rows = target_positions.clamp(max=docs.numel() - 1)
        valid = (target_positions < docs.numel()) & (docs[anchors] == docs[target_rows])
        valid &= mask[0, target_rows]
        assert metrics[f"position_{step}_acc_total"] == valid.sum()
        logits = full_logits[:, step, anchors]
        torch.testing.assert_close(predictions[step], logits.argmax(-1))
        for fn, weight in loss_config.values():
            values = fn(logits, teacher[:, target_rows])
            expected = expected + weight * decay**step * (
                (values * valid).sum() / (valid.sum() + 1e-5)
            )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected.backward()
    for (name, param), (_, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if param.requires_grad:
            torch.testing.assert_close(
                param.grad, other.grad, atol=2e-5, rtol=2e-4, msg=name
            )


def test_no_eligible_starts_produce_zero_gradients_and_metrics():
    torch.manual_seed(1)
    model = make_model(layers=1, loops=1)
    data = batch(4)
    _, loss, metrics = model(
        **data,
        loss_mask=torch.zeros(1, 4),
        verifier_last_hidden_states=torch.randn(1, 4, 16),
        max_anchors=2,
        ttt_steps=3,
        loss_config=resolve_loss_config("kl_div", implementation="eager"),
    )
    assert loss.item() == 0
    assert metrics["eal_total"].item() == 0
    loss.backward()
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert not parameter.grad.any()
