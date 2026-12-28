"""Per-position training, frozen prefixes and LEAGLE cache identity."""

import copy

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.models.leagle import LEagleSpeculatorConfig
from speculators.models.sparse_teacher import SparseTeacher

from .test_leagle import batch, forward_logits, make_model
from .test_leagle_training_diagnostics import packed_batch


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(83)
    torch.set_num_threads(1)


def grow(model, steps=3, *, fusion=False, heads=False):
    model.config.independent_decoders = True
    model.config.independent_fusion = fusion
    model.config.independent_heads = heads
    for _ in range(steps - 1):
        model.add_step_decoder()
    return model


@pytest.mark.parametrize("independent", [False, True])
def test_fresh_positions_have_distinct_reproducible_weights(independent):
    model = grow(
        make_model(candidate_head=True, candidate_rerank=False).bfloat16(),
        steps=1,
        fusion=independent,
        heads=independent,
    )
    replica = copy.deepcopy(model)
    for draft in (model, replica):
        before = torch.get_rng_state()
        draft.add_step_decoder(copy_previous=False)
        draft.add_step_decoder(copy_previous=False)
        assert torch.equal(before, torch.get_rng_state())
        expected = 2 if independent else 0
        assert len(draft.step_fusions) == len(draft.step_heads) == expected
        assert "copy_previous_decoder" not in draft.config.model_dump()

    for stacks, other in (
        (model.step_decoders, replica.step_decoders),
        (model.step_fusions, replica.step_fusions),
        (model.step_heads, replica.step_heads),
    ):
        if not stacks:
            continue
        for first, second, repeated in zip(
            stacks[0].parameters(),
            stacks[1].parameters(),
            other[1].parameters(),
            strict=True,
        ):
            assert second.dtype == torch.bfloat16
            assert torch.equal(second, repeated)
            if first.ndim == 2:
                assert not torch.equal(first, second)


@pytest.mark.parametrize("fusion", [False, True])
def test_copied_decoders_keep_predictions_and_only_last_step_loss(fusion):
    shared = make_model()
    draft = grow(copy.deepcopy(shared), fusion=fusion)
    inputs = packed_batch()
    options = {
        "ttt_step_loss_decay": 0.8,
        "loss_config": resolve_loss_config("kl_div", implementation="eager"),
    }
    reference, (_, total, metrics) = forward_logits(
        shared, inputs, ttt_steps=3, **options
    )
    _, prefix, _ = shared(**inputs, ttt_steps=2, **options)
    actual, (_, loss, counts) = forward_logits(draft, inputs, **options)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(loss, total - prefix)
    assert counts["supervision_total"] == 2
    for key, value in metrics.items():
        if not key.startswith("loss_"):
            torch.testing.assert_close(counts[key], value)
    assert draft.config.context_layer_count == 6
    assert draft.config.speculators_config.proposal_methods[0].speculative_tokens == 3
    assert not draft.layers.training
    assert not draft.step_decoders[0].training
    assert draft.step_decoders[1].training


def test_frozen_prefix_skips_vocabulary_projection_between_metric_steps():
    draft = grow(make_model())
    inputs = packed_batch()
    options = {
        "loss_config": resolve_loss_config("kl_div", implementation="eager"),
        "return_predictions": False,
        "max_anchors": 5,
    }
    full, (_, reference, _) = forward_logits(
        draft, inputs, **options, collect_metrics=True
    )
    last, (_, loss, counts) = forward_logits(
        draft, inputs, **options, collect_metrics=False
    )
    assert full.shape[1] == 3
    torch.testing.assert_close(last, full[:, -1:])
    torch.testing.assert_close(loss, reference)
    assert counts["supervision_total"] == 1


@pytest.mark.parametrize(
    ("low_rank", "heads"), [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("top_k", [False, True])
@pytest.mark.parametrize("anchors", [0, 5])
@pytest.mark.parametrize("fusion", [False, True])
def test_only_last_decoder_updates_with_optimized_or_dense_training(
    low_rank, heads, top_k, anchors, fusion
):
    draft = grow(
        make_model(attention="sdpa", candidate_head=low_rank, candidate_rerank=False),
        fusion=fusion,
        heads=heads,
    ).train()
    with torch.no_grad():
        for stack in draft.step_decoders:
            stack[0].self_attn.k_proj.weight.normal_(std=0.2)
            stack[0].self_attn.v_proj.weight.normal_(std=0.2)
        for group in draft.step_fusions:
            group.fc.weight.normal_(std=0.3)
            group.state_norm.weight.uniform_(0.5, 1.5)
        for head in draft.step_heads:
            head.down_proj.weight.normal_(std=0.1)
            head.up_proj.weight.normal_(std=0.1)
    inputs = packed_batch()
    if top_k:
        inputs["verifier_last_hidden_states"] = SparseTeacher(
            offsets=torch.arange(10),
            ids=torch.arange(9),
            probs=torch.full((9,), 0.9),
            tail=torch.full((9,), 0.1),
            vocab_size=24,
        )
    options = {
        "loss_config": resolve_loss_config(
            '{"ce": 0.1, "tv": 0.9}', implementation="eager"
        ),
        "max_anchors": anchors,
        "return_predictions": False,
    }
    reference = copy.deepcopy(draft)
    _, expected, _ = reference(**inputs, **options, collect_metrics=True)
    expected.backward()
    draft.set_activation_checkpointing(True)
    _, loss, counts = draft(
        **inputs,
        **options,
        collect_metrics=False,
        leagle_reuse_training_kv=True,
        leagle_masked_head=True,
        leagle_sparse_attention=True,
        leagle_teacher_cache=True,
        leagle_cache_teacher_indices=True,
        leagle_attn_chunk_size=3,
        leagle_loss_chunk_size=2,
    )
    torch.testing.assert_close(loss, expected)
    assert counts["supervision_total"] == (1 if anchors else 2)
    loss.backward()
    saved = copy.deepcopy(draft.state_dict())
    gradients = dict(reference.named_parameters())
    for name, p in draft.named_parameters():
        active = name.startswith(
            ("step_decoders.1.", "step_fusions.1.", "step_heads.1.")
        )
        assert p.requires_grad == active
        assert (p.grad is not None) == active
        if active:
            torch.testing.assert_close(
                p.grad, gradients[name].grad, atol=1e-6, rtol=1e-4
            )
    torch.optim.AdamW(draft.parameters(), lr=0.01).step()
    changed = {k for k, p in draft.state_dict().items() if not torch.equal(saved[k], p)}
    assert changed
    assert all(
        k.startswith(("step_decoders.1.", "step_fusions.1.", "step_heads.1."))
        for k in changed
    )
    if heads:
        assert {
            "step_heads.1.down_proj.weight",
            "step_heads.1.up_proj.weight",
        } <= changed
    if fusion:
        for name in draft.step_fusions[-1]:
            assert f"step_fusions.1.{name}.weight" in changed


@pytest.mark.parametrize("length", [2, 6])
@pytest.mark.parametrize("collect", [False, True])
def test_no_active_targets_still_connects_distributed_backward(length, collect):
    draft = grow(make_model(layers=1, loops=1), fusion=True)
    inputs = batch(length)
    inputs["document_ids"] = torch.arange(length).unsqueeze(0)
    _, loss, counts = draft(
        **inputs,
        verifier_last_hidden_states=torch.randn(1, length, 16),
        max_anchors=1,
        leagle_teacher_cache=True,
        leagle_masked_head=True,
        loss_config=resolve_loss_config("kl_div", implementation="eager"),
        return_predictions=False,
        collect_metrics=collect,
    )
    assert loss.item() == counts["supervision_total"].item() == 0
    loss.backward()
    for p in (p for p in draft.parameters() if p.requires_grad):
        assert p.grad is not None
        assert not p.grad.count_nonzero()


@pytest.mark.parametrize("loop_mode", ["full", "attn", "ffn"])
@pytest.mark.parametrize("fusion", [False, True])
def test_independent_packed_rollouts_match_inference(loop_mode, fusion):
    draft = grow(make_model(loop_mode=loop_mode), fusion=fusion).eval()
    with torch.no_grad():
        for stack in draft.step_decoders:
            stack[0].self_attn.v_proj.weight.normal_(std=0.3)
        for group in draft.step_fusions:
            for param in group.parameters():
                param.mul_(torch.rand_like(param) + 0.5)
    inputs = batch()
    scores, _ = forward_logits(draft, inputs, teacher_forcing=False)
    for anchor in (0, 4):
        _, proposed = draft.propose(
            inputs["hidden_states"][:, : anchor + 1],
            inputs["input_ids"][:, anchor : anchor + 1],
        )
        torch.testing.assert_close(scores[:, :, anchor], proposed, atol=2e-6, rtol=2e-5)


def test_shared_serialization_and_incompatible_decoder_layouts():
    shared = make_model()
    fields = shared.config.model_dump()
    assert "independent_decoders" not in fields
    assert "num_step_decoders" not in fields
    assert "independent_fusion" not in fields
    assert "independent_heads" not in fields
    with pytest.raises(ValueError, match="requires independent_decoders"):
        LEagleSpeculatorConfig(**fields, independent_fusion=True)
    with pytest.raises(ValueError, match="Multiple step decoders"):
        LEagleSpeculatorConfig(**fields, num_step_decoders=2)
    fields.update(independent_decoders=True, leagle_block_size=2)
    with pytest.raises(ValueError, match="leagle_block_size"):
        LEagleSpeculatorConfig(**fields)
    draft = grow(shared).eval()
    with pytest.raises(ValueError, match="ttt_steps"):
        draft(**packed_batch(), ttt_steps=2)
    with pytest.raises(ValueError, match="num_tokens"):
        draft.propose(
            torch.randn(1, 1, 32), torch.ones(1, 1, dtype=torch.long), num_tokens=4
        )


def test_full_fusion_copies_only_the_last_position_and_preserves_prefix():
    draft = grow(make_model(), steps=2, fusion=True).eval()
    first = draft.step_fusions[0]
    names = {"fc", "hidden_norm", "state_norm", "embed_norm", "input_fc", "norm"}
    assert set(first) == names
    with torch.no_grad():
        for name in names:
            source = getattr(draft, name).weight
            target = first[name].weight
            assert target.data_ptr() != source.data_ptr()
            torch.testing.assert_close(target, source)
            target.add_(0.3)
    draft.add_step_decoder()
    last = draft.step_fusions[1]
    for name in names:
        assert last[name].weight.data_ptr() != first[name].weight.data_ptr()
        torch.testing.assert_close(last[name].weight, first[name].weight)
    inputs = batch()
    before, _ = forward_logits(draft, inputs)
    with torch.no_grad():
        last.norm.weight.zero_()
    after, _ = forward_logits(draft, inputs)
    torch.testing.assert_close(before[:, :2], after[:, :2])
    assert before[:, 2].count_nonzero()
    assert not after[:, 2].count_nonzero()


def test_output_projections_grow_from_predecessor_and_require_complete_weights():
    draft = grow(
        make_model(candidate_head=True, candidate_rerank=False),
        steps=2,
        fusion=True,
        heads=True,
    )
    with torch.no_grad():
        for p in draft.head_for_step(1).parameters():
            p.add_(0.25)
    draft.add_step_decoder()
    for group in ("down_proj", "up_proj"):
        weights = [getattr(draft.head_for_step(i), group).weight for i in range(3)]
        assert len({w.data_ptr() for w in weights}) == 3
        assert not torch.equal(weights[0], weights[1])
        torch.testing.assert_close(weights[1], weights[2])
        assert [w.requires_grad for w in weights] == [False, False, True]
    assert draft.config.model_dump()["independent_heads"]
    for key in ("candidate_head.down_proj.weight", "step_heads.1.up_proj.weight"):
        state = draft.state_dict()
        state.pop(key)
        with pytest.raises(ValueError, match="step decoder weights"):
            draft._prepare_checkpoint_state_dict(state)
        with pytest.raises(ValueError, match="step decoder weights"):
            draft._prepare_missing_checkpoint_weights({"missing_keys": [key]})


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("amp", [False, True])
def test_distinct_heads_match_dense_logits_loss_and_gradients(joint, masked, amp):
    reference = grow(
        make_model(
            layers=1,
            loops=1,
            attention="sdpa",
            candidate_head=True,
            candidate_rerank=False,
        ),
        fusion=True,
        heads=True,
    )
    with torch.no_grad():
        for p in reference.step_heads.parameters():
            p.normal_(std=0.15)
    reference.prepare_step_decoder_training(joint=joint)
    optimized = copy.deepcopy(reference)
    inputs = packed_batch()
    options = {
        "loss_config": resolve_loss_config(
            '{"ce": 0.1, "tv": 0.9}', implementation="eager"
        ),
        "ttt_step_loss_decay": 0.8,
    }
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        predictions, loss, counts = reference(**inputs, **options)
        actual, other_loss, other_counts = optimized(
            **inputs,
            **options,
            leagle_chunked_loss=True,
            leagle_loss_chunk_size=2,
            leagle_masked_head=masked,
            leagle_teacher_cache=True,
            leagle_cache_frozen_head_weights=True,
            leagle_checkpoint_loss_chunks=True,
        )
    torch.testing.assert_close(actual, predictions)
    torch.testing.assert_close(other_loss, loss)
    for step in range(3):
        key = f"position_{step}_loss_sum"
        torch.testing.assert_close(other_counts[key], counts[key])
    loss.backward()
    other_loss.backward()
    for name, p in reference.named_parameters():
        other = optimized.get_parameter(name)
        if p.requires_grad:
            assert p.grad is not None, name
            torch.testing.assert_close(
                other.grad,
                p.grad,
                atol=2e-4 if amp else 2e-6,
                rtol=0.03 if amp else 2e-4,
            )
        else:
            assert other.grad is None


@pytest.mark.parametrize(
    "options",
    [
        {"candidate_head": True, "candidate_rerank": False},
        {"independent_decoders": True, "candidate_head": False},
        {
            "independent_decoders": True,
            "candidate_head": True,
            "candidate_rerank": True,
        },
    ],
)
def test_private_heads_require_independent_low_rank_main(options):
    config = make_model().config.model_dump()
    config.update(options, independent_heads=True)
    with pytest.raises(ValueError, match="Independent heads"):
        LEagleSpeculatorConfig(**config)
