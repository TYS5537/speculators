"""Tests for sample_from_anchor behavior in DSpark models."""

import pytest
from transformers import Qwen3Config

from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig


class TestSampleFromAnchorDSpark:
    """Tests for DSpark sample_from_anchor behavior."""

    def test_default_is_true(self):
        """DSpark should default to sample_from_anchor=True."""
        config = DSparkSpeculatorConfig(draft_vocab_size=128, block_size=4)
        assert config.sample_from_anchor

    def test_can_override_to_false(self):
        """DSpark can be configured with sample_from_anchor=False."""
        config = DSparkSpeculatorConfig(
            draft_vocab_size=128, block_size=4, sample_from_anchor=False
        )
        assert not config.sample_from_anchor


@pytest.mark.parametrize(
    ("options", "expected_tokens"),
    [({}, 8), ({"sample_from_anchor": True}, 8), ({"sample_from_anchor": False}, 7)],
    ids=["default", "sample", "skip"],
)
def test_speculative_tokens_match_anchor_sampling(tmp_path, options, expected_tokens):
    verifier = Qwen3Config(num_hidden_layers=2)
    verifier.save_pretrained(tmp_path)
    kwargs = DSparkDraftModel._build_base_config_kwargs(
        verifier_config=verifier,
        verifier_name_or_path=str(tmp_path),
        draft_vocab_size=128,
        block_size=8,
        target_layer_ids=[0],
        **options,
    )
    assert kwargs["sample_from_anchor"] is options.get("sample_from_anchor", True)
    proposal = kwargs["speculators_config"].proposal_methods[0]
    assert proposal.speculative_tokens == expected_tokens
