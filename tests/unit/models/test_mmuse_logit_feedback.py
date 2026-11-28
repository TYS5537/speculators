"""Distribution-feedback ablation skips encoding while preserving other inputs."""

import pytest
import torch
from transformers import Qwen3Config

from speculators import SpeculatorModel
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.dflash import core as dflash_core
from speculators.models.mmuse import MMuseDraftModel, MMuseSpeculatorConfig
from speculators.models.mmuse.runtime_types import TrainingBlocks
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.optimizers import split_named_params_for_muon


def _model(*, enabled=False, sample=True, selector="none", hidden_feedback=False):
    transformer = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=32,
        layer_types=["full_attention"],
    )
    transformer._attn_implementation = "eager"
    config = MMuseSpeculatorConfig(
        transformer_layer_config=transformer,
        draft_vocab_size=32,
        block_size=3,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        markov_rank=0,
        enable_confidence_head=False,
        speculators_config=SpeculatorsConfig(
            algorithm="mmuse",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=None, architectures=["Qwen3ForCausalLM"]
            ),
        ),
        enable_correction_head=True,
        correction_output_mode="logits",
        correction_logit_feedback=enabled,
        correction_hidden_size=16,
        correction_rank=4,
        correction_num_heads=4,
        correction_hidden_feedback=hidden_feedback,
        correction_project_corrected_hidden=True,
        correction_lm_head_fusion=True,
        sample_from_anchor=sample,
        dflash2_candidate_selector=selector != "none",
        dflash2_selector_rank=4,
        dflash2_selector_top_k=4,
        selector_correction_feedback="corrected"
        if selector == "corrected"
        else "static",
    )
    model = MMuseDraftModel(config).eval()
    with torch.no_grad():
        model.embed_tokens.weight.normal_(std=0.1)
        model.lm_head.weight.normal_(std=0.1)
        model.verifier_lm_head.weight.normal_(std=0.1)
        model.verifier_norm.weight.fill_(1.0)
        model.correction_head.correction_up.weight.normal_(std=0.1)
        model.correction_head.auxiliary_hidden_up.weight.normal_(std=0.1)
    return model


def test_old_weights_load_strictly_and_disabled_feedback_matches_zero_feature():
    torch.manual_seed(31)
    original = _model(enabled=True).double()
    torch.manual_seed(31)
    disabled = _model().double()
    torch.testing.assert_close(
        original.state_dict(), disabled.state_dict(), rtol=0, atol=0
    )
    loaded = disabled.load_state_dict(original.state_dict(), strict=True)
    assert not loaded.missing_keys
    assert not loaded.unexpected_keys
    previous = torch.randn(2, 3, 16, dtype=torch.float64)
    hidden = torch.randn_like(previous, requires_grad=True)
    positions = torch.arange(3).expand(2, -1)
    expected = original.correction_head(
        previous,
        hidden,
        positions,
        previous_logits=torch.randn(2, 3, 32, dtype=torch.float64),
        previous_logits_mask=torch.zeros(2, 3, dtype=torch.bool),
    )
    actual = disabled.correction_head(previous, hidden, positions)
    for left, right in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    actual_grad = torch.autograd.grad(
        actual[0].square().sum(), hidden, retain_graph=True
    )
    expected_grad = torch.autograd.grad(expected[0].square().sum(), hidden)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    muon, adamw = split_named_params_for_muon(disabled, training_recipe="legacy")
    assert all("previous_logits_" not in name for name, _ in muon + adamw)


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("selector", ["none", "static", "corrected"])
@pytest.mark.parametrize("hidden_feedback", [False, True])
def test_training_and_rollout_never_execute_disabled_distribution_feedback(
    monkeypatch, sample, selector, hidden_feedback
):
    torch.manual_seed(47)
    model = _model(sample=sample, selector=selector, hidden_feedback=hidden_feedback)
    head = model.correction_head

    def forbidden(*_args, **_kwargs):
        raise AssertionError(
            "Disabled feedback must not encode or project distributions"
        )

    monkeypatch.setattr(head, "encode_previous_distribution", forbidden)
    monkeypatch.setattr(head.previous_logits_down, "forward", forbidden)
    monkeypatch.setattr(head.previous_logits_proj, "forward", forbidden)
    assert not head.previous_logits_down.weight.requires_grad
    assert not head.previous_logits_proj.weight.requires_grad
    calls = []
    head.register_forward_pre_hook(
        lambda _module, args, kwargs: calls.append(kwargs), with_kwargs=True
    )
    hidden = torch.randn(2, 3, 16, requires_grad=True)
    ids = torch.randint(0, 32, (2, 3))
    positions = torch.arange(3).expand(2, -1)
    base = model.lm_head(hidden)
    targets = torch.randn(1, 6, 32, requires_grad=True)
    model.train()
    conditioning = model._prepare_selector_conditioning(
        base.reshape(1, 6, 32),
        targets,
        hidden,
        block_tokens=ids,
        aligned_loss_mask=torch.ones(1, 6),
        prev_token_ids=ids,
        block_positions=positions,
        correction_output_mode="logits",
    )
    assert conditioning.previous_rank_features is None
    assert conditioning.previous_logits_mask is None
    blocks = TrainingBlocks(
        ids, conditioning.previous_token_ids, hidden, positions, base
    )
    output = model._run_teacher_forced_correction(
        blocks, targets, conditioning, correction_output_mode="logits"
    )
    assert torch.isfinite(output.logits).all()
    output.logits.square().sum().backward()
    assert targets.grad is None  # Teacher logits no longer enter Correction inputs.
    assert torch.count_nonzero(head.correction_up.weight.grad) > 0
    assert torch.count_nonzero(hidden.grad) > 0
    assert head.previous_logits_down.weight.grad is None
    if hidden_feedback:
        assert torch.count_nonzero(head.hidden_feedback_proj.weight.grad) > 0
    if selector != "none":
        assert any("current_token_embeddings" in kwargs for kwargs in calls)
    calls.clear()
    model.eval()
    tokens, logits = model.rollout_correction(
        hidden.detach(), ids[:, 0], base_logits=base.detach()
    )  # Even a reserved anchor no longer requires initial target logits.
    assert tokens.shape == (2, 3)
    assert logits.shape == (2, 3, 32)
    assert torch.isfinite(logits).all()
    assert len(calls) == 3 - int(not sample)
    for kwargs in calls:
        assert not (
            {"previous_logits", "previous_logits_mask", "previous_rank_features"}
            & kwargs.keys()
        )
        assert ("previous_corrected_hidden" in kwargs) == hidden_feedback


@pytest.mark.parametrize(
    "name", ["previous_logits", "previous_logits_mask", "previous_rank_features"]
)
def test_disabled_head_rejects_supplied_distribution_inputs(name):
    model = _model()
    with pytest.raises(ValueError, match="enabled logit feedback"):
        model.correction_head(
            torch.zeros(2, 3, 16),
            torch.zeros(2, 3, 16),
            torch.arange(3).expand(2, -1),
            **{name: torch.empty(0)},
        )


def test_saved_ablation_and_legacy_default_are_explicit(tmp_path):
    config = _model().config
    config.save_pretrained(tmp_path)
    restored = MMuseSpeculatorConfig.from_pretrained(tmp_path, local_files_only=True)
    assert restored.correction_logit_feedback is False
    legacy = config.to_dict()
    legacy.pop("correction_logit_feedback")
    assert MMuseSpeculatorConfig.from_dict(legacy).correction_logit_feedback is True


@pytest.mark.parametrize("ablate_existing", [False, True])
def test_hf_loading_preserves_frozen_feedback_weights(tmp_path, ablate_existing):
    model = _model(enabled=ablate_existing)
    model.save_pretrained(tmp_path)
    if ablate_existing:
        model.config.correction_logit_feedback = False
        model.config.save_pretrained(tmp_path)
    loaded, info = SpeculatorModel.from_pretrained(
        tmp_path, local_files_only=True, output_loading_info=True
    )
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    assert loaded.correction_head.enable_logit_feedback is False
    for name in ("previous_logits_down", "previous_logits_proj"):
        actual = getattr(loaded.correction_head, name).weight
        torch.testing.assert_close(actual, getattr(model.correction_head, name).weight)
        assert not actual.requires_grad


@pytest.mark.parametrize("hidden_feedback", [False, True])
def test_full_training_forward_backward_without_distribution_feedback(
    monkeypatch, hidden_feedback
):
    model = _model(selector="corrected", hidden_feedback=hidden_feedback).train()
    monkeypatch.setattr(
        dflash_core,
        "select_anchors",
        lambda *_args, **_kwargs: (torch.tensor([1, 4]), torch.tensor([True, True])),
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Full forward must skip feedback encoding")

    monkeypatch.setattr(
        model.correction_head, "encode_previous_distribution", forbidden
    )
    _, loss, _ = model(
        hidden_states=torch.randn(1, 8, 32),
        input_ids=torch.arange(1, 9).unsqueeze(0),
        loss_mask=torch.ones(1, 8),
        verifier_last_hidden_states=torch.randn(1, 8, 16),
        document_ids=torch.zeros(1, 8, dtype=torch.long),
        max_anchors=2,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(model.correction_head.correction_up.weight.grad) > 0
