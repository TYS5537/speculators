"""Offline DSpark block-15 training and checkpoint round-trip regression."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig, Qwen3Config

from speculators import (
    DSparkDraftModel,
    DSparkSpeculatorConfig,
    SpeculatorModel,
    SpeculatorModelConfig,
    SpeculatorsConfig,
    VerifierConfig,
)
from speculators.proposals import GreedyTokenProposalConfig


def test_only_dspark_is_registered():
    for base in (SpeculatorModel, SpeculatorModelConfig):
        builtins = {
            name
            for name, cls in base.registry.items()
            if cls.__module__.startswith("speculators.")
        }
        assert builtins == {"dspark"}


@pytest.mark.parametrize("draft_vocab_size", [16, 32])
def test_block15_backward_and_checkpoint_roundtrip(tmp_path, draft_vocab_size):
    torch.manual_seed(7)
    verifier_dir = tmp_path / "verifier"
    decoder = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        max_position_embeddings=128,
        _attn_implementation="eager",
    )
    decoder.save_pretrained(verifier_dir)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(32, 16),
            "lm_head.weight": torch.randn(32, 16),
            "model.norm.weight": torch.ones(16),
        },
        verifier_dir / "model.safetensors",
    )
    config = DSparkSpeculatorConfig(
        transformer_layer_config=decoder,
        draft_vocab_size=draft_vocab_size,
        block_size=15,
        mask_token_id=0,
        aux_hidden_state_layer_ids=[0],
        markov_rank=4,
        speculators_config=SpeculatorsConfig.with_proposal(
            algorithm="dspark",
            proposal=GreedyTokenProposalConfig(speculative_tokens=15),
            verifier=VerifierConfig(
                name_or_path=str(verifier_dir), architectures=["Qwen3ForCausalLM"]
            ),
        ),
    )
    model = DSparkDraftModel(config)
    if draft_vocab_size < 32:
        mask = torch.arange(32) < draft_vocab_size
        model.load_vocab_mappings(mask, torch.zeros(draft_vocab_size, dtype=torch.long))
    model.load_verifier_weights()
    batch = {
        "hidden_states": torch.randn(1, 32, 16),
        "input_ids": torch.randint(0, 32, (1, 32)),
        "loss_mask": torch.ones(1, 32),
        "verifier_last_hidden_states": torch.randn(1, 32, 16),
        "document_ids": torch.zeros(1, 32, dtype=torch.long),
        "max_anchors": 2,
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    _, loss, _ = model(**batch)
    assert torch.isfinite(loss)
    loss.backward()
    for prefix in ("layers.", "markov_head.", "confidence_head."):
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(prefix)]
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
        assert all(torch.isfinite(g).all() for g in grads if g is not None)
    optimizer.step()
    checkpoint = tmp_path / "draft"
    model.save_pretrained(checkpoint)
    loaded_config = SpeculatorModelConfig.from_pretrained(
        checkpoint, local_files_only=True
    )
    # Attention backend is a runtime choice and is not serialized by Transformers.
    loaded_config.transformer_layer_config._attn_implementation = "eager"
    loaded = SpeculatorModel.from_pretrained(
        checkpoint, config=loaded_config, local_files_only=True
    )
    assert isinstance(loaded, DSparkDraftModel)
    assert loaded.config.block_size == 15
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)
    model.eval()
    loaded.eval()
    torch.manual_seed(11)
    expected = model(**batch)[1]
    torch.manual_seed(11)
    actual = loaded(**batch)[1]
    torch.testing.assert_close(actual, expected)


def test_checkpoint_type_check_uses_requested_revision(monkeypatch):
    config = DSparkSpeculatorConfig(
        speculators_config=SpeculatorsConfig.with_proposal(
            algorithm="dspark",
            proposal=GreedyTokenProposalConfig(speculative_tokens=15),
            verifier=VerifierConfig(name_or_path="verifier", architectures=[]),
        )
    )
    seen = []

    def get_config_dict(_cls, path, **kwargs):
        seen.append((path, kwargs))
        return config.to_dict(), {}

    monkeypatch.setattr(
        PretrainedConfig, "get_config_dict", classmethod(get_config_dict)
    )
    _, loaded = DSparkDraftModel._resolve_pretrained_config(
        "owner/checkpoint",
        config=None,
        cache_dir="cache",
        force_download=False,
        local_files_only=True,
        token=False,
        revision="dspark-revision",
        verifier=None,
    )
    assert isinstance(loaded, DSparkSpeculatorConfig)
    assert len(seen) == 2
    for path, kwargs in seen:
        assert path == "owner/checkpoint"
        assert kwargs["revision"] == "dspark-revision"
        assert kwargs["local_files_only"] is True
        assert kwargs["token"] is False
