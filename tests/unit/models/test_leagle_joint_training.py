"""Joint updates after growing a chain of independent LEAGLE decoders."""

import copy

import pytest
import torch

from speculators.losses import resolve_loss_config

from .test_leagle import batch, forward_logits, make_model
from .test_leagle_step_decoders import grow


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(71)
    torch.set_num_threads(1)


@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize(
    ("low_rank", "heads"), [(False, False), (True, False), (True, True)]
)
def test_joint_update_matches_shared_unroll_with_untied_weights(
    fusion, low_rank, heads
):
    shared = make_model(
        layers=1,
        loops=1,
        attention="sdpa",
        candidate_head=low_rank,
        candidate_rerank=False,
    )
    draft = grow(copy.deepcopy(shared), steps=7, fusion=fusion, heads=heads)
    draft.prepare_step_decoder_training(joint=True)
    draft.set_activation_checkpointing(True)
    inputs = batch(12)
    inputs["verifier_last_hidden_states"] = torch.randn(1, 12, 16)
    options = {
        "loss_config": resolve_loss_config(
            '{"ce": 0.1, "tv": 0.9}', implementation="eager"
        ),
        "return_predictions": False,
        "collect_metrics": False,
    }
    _, reference, _ = shared(**inputs, ttt_steps=7, **options)
    reference.backward()
    _, loss, _ = draft(
        **inputs,
        **options,
        leagle_reuse_training_kv=True,
        leagle_masked_head=True,
        leagle_sparse_attention=True,
        leagle_teacher_cache=True,
        leagle_cache_teacher_indices=True,
        leagle_attn_chunk_size=4,
        leagle_loss_chunk_size=3,
    )
    torch.testing.assert_close(loss, reference)
    loss.backward()

    # At identical initialization, summing the seven untied gradients must
    # recover the shared gradient, including terms from later positions.
    for name, param in shared.named_parameters():
        group, _, suffix = name.partition(".")
        copies = [draft.get_parameter(name)]
        if group == "layers":
            copies.extend(stack.get_parameter(suffix) for stack in draft.step_decoders)
        elif heads and group == "candidate_head":
            copies.extend(head.get_parameter(suffix) for head in draft.step_heads)
        elif fusion and group in draft.step_fusions[0]:
            copies.extend(stack.get_parameter(name) for stack in draft.step_fusions)
        else:
            assert not copies[0].requires_grad
            assert copies[0].grad is None
            continue
        assert len({p.data_ptr() for p in copies}) == 7
        assert all(p.grad is not None and p.grad.count_nonzero() for p in copies)
        torch.testing.assert_close(
            sum(p.grad for p in copies), param.grad, atol=2e-6, rtol=2e-4
        )


def test_final_prediction_reaches_earlier_positions_and_policy_is_transient():
    draft = grow(make_model(layers=1, loops=1), fusion=True)
    inputs = batch()
    before, _ = forward_logits(draft.eval(), inputs)
    config = draft.config.model_dump()
    draft.prepare_step_decoder_training(joint=True)
    assert not any(m.training for m in draft.modules())
    after, _ = forward_logits(draft.train(), inputs)
    torch.testing.assert_close(after, before)
    assert draft.config.model_dump() == config
    assert all(
        m.training
        for m in [draft.layers, draft.fc, *draft.step_decoders, *draft.step_fusions]
    )
    after[:, -1].square().mean().backward()
    for layer in draft.iter_context_layers():
        assert layer.self_attn.v_proj.weight.grad.count_nonzero()
    for fc in (draft.fc, *(group.fc for group in draft.step_fusions)):
        assert fc.weight.grad.count_nonzero()

    with pytest.raises(ValueError, match="grow"):
        draft.add_step_decoder()
    draft.prepare_step_decoder_training()
    assert not draft.leagle_joint_training
    assert not draft.fc.training
    assert not draft.layers.training
    for name, p in draft.named_parameters():
        assert p.requires_grad == name.startswith(
            ("step_decoders.1.", "step_fusions.1.")
        )


@pytest.mark.parametrize("independent", [False, True])
def test_joint_requires_a_chain(independent):
    draft = make_model()
    draft.config.independent_decoders = independent
    with pytest.raises(ValueError, match="multiple independent decoders"):
        draft.prepare_step_decoder_training(joint=True)
    assert not draft.leagle_joint_training
