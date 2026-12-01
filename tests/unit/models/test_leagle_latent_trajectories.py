"""Compare a packed latent training round with independent single-prefix unrolls."""

import copy

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.models.leagle.attention import rollout_mask

from .test_leagle import batch, make_model


def single_trajectory(model, data, anchor, steps):
    docs = data["document_ids"][0]
    prefix = (docs == docs[anchor]) & (torch.arange(docs.numel()) <= anchor)
    context = model.hidden_norm(model.fc(data["hidden_states"][:, prefix]))
    positions = data["position_ids"][:, prefix] - 1
    state = context[:, -1:]
    caches = [None] * model.config.attention_depth
    logits = []
    for step in range(steps):
        query = positions[:, -1:] + step + 1
        mask = model._create_mask(
            rollout_mask(positions[0], query[0, 0], step),
            1,
            positions.shape[1] + step + 1,
            positions.device,
        )
        tokens = data["input_ids"][:, anchor : anchor + 1] if step == 0 else None
        scores, state, caches, _ = model._step(
            tokens, state, context, positions, query, {None: mask}, caches
        )
        logits.append(scores)
    return torch.cat(logits, dim=1)


@pytest.mark.parametrize("teacher_forcing", [True, False])
def test_seven_step_latent_training_matches_separate_prefix_losses_and_gradients(
    teacher_forcing,
):
    torch.set_num_threads(1)
    torch.manual_seed(27)
    model = make_model(layers=1, loops=2)
    model.config.latent_rollout = True
    reference = copy.deepcopy(model)
    data = batch(12)
    data["input_ids"] = torch.arange(12)[None]
    data["document_ids"] = torch.tensor([[0] * 8 + [1] * 3 + [-1]])
    data["position_ids"] = torch.tensor([list(range(1, 9)) + [1, 2, 3, 0]])
    mask = torch.tensor([[1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0]]).bool()
    labels = torch.randn(1, 12, 16)
    loss_config = resolve_loss_config('{"ce":0.1,"tv":0.9}', implementation="eager")
    steps, decay = 7, 0.8
    events, anchor_inputs = [], []
    hooks = [
        model.embed_tokens.register_forward_pre_hook(
            lambda _m, args: anchor_inputs.append(args[0][0].clone())
        ),
        model.norm.register_forward_hook(lambda *_: events.append("state")),
        model.lm_head.register_forward_hook(lambda *_: events.append("readout")),
    ]
    try:
        predictions, loss, metrics = model(
            **data,
            verifier_last_hidden_states=labels,
            loss_mask=mask,
            max_anchors=6,
            ttt_steps=steps,
            ttt_step_loss_decay=decay,
            loss_config=loss_config,
            teacher_forcing=teacher_forcing,
        )
    finally:
        for hook in hooks:
            hook.remove()
    assert events == ["state"] * steps + ["readout"]
    assert len(anchor_inputs) == 1
    anchors = anchor_inputs[0]
    assert anchors.numel() == 6
    docs = data["document_ids"][0]
    logits = torch.cat(
        [single_trajectory(reference, data, i, steps) for i in anchors.tolist()]
    )
    model.eval()
    for lane, anchor in enumerate(anchors.tolist()):
        prefix = (docs == docs[anchor]) & (torch.arange(docs.numel()) <= anchor)
        ids, proposed = model.propose(
            data["hidden_states"][:, prefix],
            data["input_ids"][:, anchor : anchor + 1],
            num_tokens=steps,
        )
        torch.testing.assert_close(proposed[0], logits[lane])
        torch.testing.assert_close(ids[0], logits[lane].argmax(-1))
    with torch.no_grad():
        teacher = reference.verifier_lm_head(reference.verifier_norm(labels))
    expected = torch.zeros(())
    for step in range(steps):
        target_rows = anchors + step
        rows = target_rows.clamp(max=docs.numel() - 1)
        valid = (
            (target_rows < docs.numel()) & mask[0, rows] & (docs[anchors] == docs[rows])
        )
        assert metrics[f"position_{step}_acc_total"] == valid.sum()
        torch.testing.assert_close(predictions[step][0], logits[:, step].argmax(-1))
        for function, weight in loss_config.values():
            values = function(logits[:, step][None], teacher[:, rows])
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
