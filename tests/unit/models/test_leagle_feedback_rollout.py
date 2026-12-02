"""Projected and distilled feedback agree in packed training and proposal decoding."""

import copy

import pytest
import torch

from .test_leagle import batch, make_model


@pytest.mark.parametrize("mode", ["state_projection", "distilled"])
@pytest.mark.parametrize("norm_output", [True, False])
def test_seven_step_feedback_uses_ar_state_weights_and_one_readout(mode, norm_output):
    torch.manual_seed(75)
    torch.set_num_threads(1)
    model = make_model(layers=1, loops=1).eval()
    model.config.norm_output = norm_output
    data = batch(8)
    context = data["hidden_states"]
    anchor = data["input_ids"][:, -1:]
    _, ar_logits = model.propose(context, anchor, num_tokens=1)
    model.configure_latent_feedback(mode, 4)
    if mode == "distilled":
        # Exercise a learned feedback contribution, beyond its zero initialization.
        with torch.no_grad():
            for weight in model.feedback_mlp.parameters():
                weight.normal_(std=0.1)
    inputs, normalized, previous, readout_shapes = [], [], [], []
    hooks = [
        model.layers[0].register_forward_pre_hook(
            lambda _, args: inputs.append(args[1])
        ),
        model.norm.register_forward_hook(lambda _, args, out: normalized.append(out)),
        model.state_norm.register_forward_hook(
            lambda _, args, out: previous.append(out)
        ),
        model.lm_head.register_forward_pre_hook(
            lambda _, args: readout_shapes.append(args[0].shape)
        ),
    ]
    try:
        ids, logits = model.propose(context, anchor, num_tokens=7)
    finally:
        for hook in hooks:
            hook.remove()
    assert readout_shapes == [(1, 7, model.hidden_size)]
    torch.testing.assert_close(logits[:, :1], ar_logits)
    for step in range(1, 7):
        state = previous[step]
        expected = model.input_fc(torch.cat([torch.zeros_like(state), state], dim=-1))
        if mode == "distilled":
            expected = expected + model.feedback_mlp(normalized[step - 1])
        torch.testing.assert_close(inputs[step], expected)
    # Last packed trajectory has the same visible target prefix as propose().
    predicted = model(**data, ttt_steps=7)
    torch.testing.assert_close(torch.stack([p[:, -1] for p in predicted], dim=1), ids)


def test_new_distilled_feedback_starts_as_state_projection():
    torch.manual_seed(8)
    model = make_model(layers=1, loops=1).eval()
    data = batch(4)
    reference = copy.deepcopy(model)
    reference.configure_latent_feedback("state_projection", 4)
    model.configure_latent_feedback("distilled", 4)
    args = (data["hidden_states"], data["input_ids"][:, -1:])
    torch.testing.assert_close(model.propose(*args), reference.propose(*args))
