"""Resolve the actual Qwen3-4B DFlash2 launcher against the typed config."""

import pytest

from speculators.train.config import TrainConfig
from tests.standalone.test_qwen4b_bestarch_scripts import (
    BASH,
    DFLASH2_TRAINER,
    training_arguments,
)

pytestmark = pytest.mark.skipif(
    not BASH, reason="Bash is required to resolve launchers"
)


def test_dflash2_recipe_shares_dspark_training_settings_with_its_own_horizon():
    draft = TrainConfig.resolve(training_arguments(DFLASH2_TRAINER)).flatten()
    baseline = TrainConfig.resolve(training_arguments("train_dspark.sh")).flatten()
    for field in (
        "verifier_name_or_path",
        "data_path",
        "vllm_endpoint",
        "training_recipe",
        "loss_implementation",
        "optimizer",
        "lr",
        "weight_decay",
        "scheduler_type",
        "scheduler_warmup_ratio",
        "total_seq_len",
        "epochs",
        "seed",
        "num_layers",
        "max_anchors",
        "target_layer_ids",
        "full_attention_indices",
        "draft_attn_impl",
        "noise_std",
    ):
        assert draft[field] == baseline[field], field
    assert draft["speculator_type"] == "dflash2"
    assert draft["block_size"] == 8
    assert baseline["block_size"] == baseline["dflash_decay_gamma"] == 15
    assert draft["loss_fn"] == "ce"
    assert draft["per_position_loss_weight"] == "fixed-exp-decay"
    assert draft["dflash_decay_gamma"] == 7.0
    assert not draft["sample_from_anchor"]
    assert draft["selector_loss_alpha"] == 0.1
    assert (draft["conv_kernel_size"], draft["conv_group_size"]) == (2, 16)
    assert (draft["selector_rank"], draft["selector_top_k"]) == (256, 16)
    assert draft["draft_vocab_size"] is None
    assert draft["save_path"] != baseline["save_path"]
    assert draft["no_resume_from_checkpoint"]
    assert draft["save_best"]
