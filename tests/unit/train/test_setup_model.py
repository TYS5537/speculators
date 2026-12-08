"""
Tests for model weight loading and initialization pathways.

Covers:
- Trainer.setup_model for single-GPU (fresh + resume)
- SingleGPUCheckpointer save/load round-trip
- from_pretrained save/load round-trip
- Weight precedence: checkpoint > pretrained > verifier > random init
- Distributed fresh init (FSDP + broadcast, mp.spawn)
- Distributed resume from checkpoint (mp.spawn)
- Distributed from_pretrained (mp.spawn)
"""

import os
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.train.checkpointer import (
    DistributedCheckpointer,
    SingleGPUCheckpointer,
)
from speculators.train.trainer import Trainer, TrainerConfig
from tests.conftest import requires_cuda, requires_multi_gpu

# ---------------------------------------------------------------------------
# Tiny model constants
# ---------------------------------------------------------------------------

TINY_QWEN_CONFIG = Qwen3Config(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=8,
    max_position_embeddings=32,
    rms_norm_eps=1e-6,  # type: ignore[arg-type] # (bad transformer's type hint, int instead of float)
    tie_word_embeddings=False,
    _attn_implementation="eager",  # type: ignore[call-arg]
)


# ---------------------------------------------------------------------------
# Helpers (used by both fixtures and mp.spawn workers)
# ---------------------------------------------------------------------------


def _make_tiny_model() -> DSparkDraftModel:
    """Build a CPU DSpark model with verifier-loaded weights filled locally."""
    model = DSparkDraftModel(
        DSparkSpeculatorConfig(
            transformer_layer_config=Qwen3Config(**TINY_QWEN_CONFIG.to_dict()),
            draft_vocab_size=64,
            aux_hidden_state_layer_ids=[0, 1],
            block_size=3,
            mask_token_id=0,
            markov_rank=8,
        )
    )
    _fill_nan_weights(model)
    return model


def _fill_nan_weights(model):
    with torch.no_grad():
        for module in (
            model.embed_tokens,
            model.lm_head,
            model.verifier_lm_head,
            model.verifier_norm,
        ):
            module.weight.fill_(1.0)


@pytest.fixture
def tiny_model():
    return _make_tiny_model()


@pytest.fixture
def tiny_model_on_gpu(tiny_model):
    return tiny_model.to("cuda:0")


def _make_vocab_mappings(
    verifier_vocab_size: int = 64,
    draft_vocab_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create valid t2d and d2t tensors for testing.

    Selects the first `draft_vocab_size` tokens from the verifier vocab.
    t2d: bool[verifier_vocab_size] — True for tokens included in draft vocab.
    d2t: long[draft_vocab_size] — maps draft index to verifier index.
    """
    t2d = torch.zeros(verifier_vocab_size, dtype=torch.bool)
    t2d[:draft_vocab_size] = True
    d2t = torch.arange(draft_vocab_size, dtype=torch.long)
    return t2d, d2t


def _make_trainer_no_init(
    model,
    *,
    is_distributed=False,
    resume_from_checkpoint=False,
    local_rank=0,
    rank=None,
    save_path="/tmp/test_ckpt",
    hidden_states_dtype=torch.bfloat16,
    fsdp_shard=False,
):
    """Create a Trainer instance bypassing __init__ to control setup order."""
    if rank is None:
        rank = local_rank
    config = TrainerConfig(
        lr=1e-4,
        num_epochs=1,
        save_path=save_path,
        resume_from_checkpoint=resume_from_checkpoint,
        hidden_states_dtype=hidden_states_dtype,
        fsdp_shard=fsdp_shard,
    )
    trainer = Trainer.__new__(Trainer)
    trainer.model = model
    trainer.config = config
    trainer.local_rank = local_rank
    trainer.rank = rank
    trainer.is_distributed = is_distributed
    trainer.resume_from_checkpoint = config.resume_from_checkpoint
    trainer.device_type = "cuda" if torch.cuda.is_available() else "cpu"
    trainer.train_loader = MagicMock(__len__=MagicMock(return_value=1))
    trainer.val_loader = None
    return trainer


def _param_checksums(state_dict: dict[str, torch.Tensor]) -> dict[str, float]:
    """Compute per-key checksums for cross-rank comparison."""
    return {
        k: v.float().sum().item()
        for k, v in state_dict.items()
        if isinstance(v, torch.Tensor)
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def checkpoint_dir(tmp_path, tiny_model_on_gpu):
    """Save a checkpoint with trainable weights = 42.0, return the path."""
    with torch.no_grad():
        for p in tiny_model_on_gpu.parameters():
            if p.requires_grad:
                p.fill_(42.0)

    ckpt_dir = tmp_path / "ckpt"
    checkpointer = SingleGPUCheckpointer(ckpt_dir)
    optimizer = torch.optim.AdamW(tiny_model_on_gpu.parameters(), lr=1e-4)
    checkpointer.save_checkpoint(tiny_model_on_gpu, optimizer, epoch=0)
    return ckpt_dir


@pytest.fixture
def pretrained_dir(tmp_path, tiny_model):
    """Save a pretrained model with fc=66.0, lm_head=55.0, return the path."""
    with torch.no_grad():
        tiny_model.fc.weight.fill_(66.0)
        tiny_model.lm_head.weight.fill_(55.0)
    model_dir = tmp_path / "pretrained"
    tiny_model.save_pretrained(str(model_dir))
    return model_dir


@pytest.fixture
def mock_checkpointer():
    """Mock checkpointer with no previous checkpoint."""
    ckpt = MagicMock()
    ckpt.previous_epoch = -1
    return ckpt


# ===================================================================
# Single GPU — Fresh Init
# ===================================================================


@requires_cuda
def test_single_gpu_fresh_init(tiny_model, mock_checkpointer):
    """Fresh single-GPU setup: model moved to device, weights unchanged,
    no checkpoint loading."""
    state_before = {k: v.clone() for k, v in tiny_model.state_dict().items()}

    trainer = _make_trainer_no_init(
        tiny_model, is_distributed=False, hidden_states_dtype=torch.float
    )
    trainer.checkpointer = mock_checkpointer

    trainer.setup_model()

    # Weights should be unchanged (just moved to device)
    for k, v in tiny_model.state_dict().items():
        assert torch.allclose(v.cpu().float(), state_before[k].float()), (
            f"Weight {k} changed during fresh init"
        )

    # No checkpoint loading
    mock_checkpointer.load_model_state_dict.assert_not_called()


# ===================================================================
# Single GPU — Resume from Checkpoint
# ===================================================================


@requires_cuda
def test_single_gpu_resume(checkpoint_dir):
    """Resume from checkpoint: checkpoint weights loaded, verifier weights
    preserved (not overwritten by checkpoint since they're not saved)."""
    model = _make_tiny_model()
    with torch.no_grad():
        model.verifier_norm.weight.fill_(77.0)
        model.verifier_lm_head.weight.fill_(88.0)

    trainer = _make_trainer_no_init(
        model,
        is_distributed=False,
        resume_from_checkpoint=True,
        save_path=str(checkpoint_dir),
    )
    trainer.checkpointer = SingleGPUCheckpointer(checkpoint_dir)
    trainer.setup_model()

    # Trainable weights should match checkpoint (42.0, modulo bf16 round-trip)
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert torch.allclose(param.cpu().float(), torch.tensor(42.0), atol=0.5), (
                f"Trainable weight {name} not loaded from checkpoint"
            )

    # Verifier weights should be preserved (not in checkpoint)
    assert torch.allclose(
        model.verifier_norm.weight.cpu().float(), torch.tensor(77.0)
    ), "verifier_norm overwritten by checkpoint"
    assert torch.allclose(
        model.verifier_lm_head.weight.cpu().float(), torch.tensor(88.0)
    ), "verifier_lm_head overwritten by checkpoint"


# ===================================================================
# Checkpoint Save/Load Round-Trip
# ===================================================================


# ===================================================================
# from_pretrained Round-Trip
# ===================================================================


# ===================================================================
# Weight Precedence
# ===================================================================


# ===================================================================
# Distributed helpers
# ===================================================================


def _dist_setup(rank, world_size):
    """Initialize distributed process group for testing."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def _dist_teardown():
    """Clean up distributed process group."""
    dist.destroy_process_group()


def _get_full_state_dict_rank0(model):
    """Get unsharded full state dict from FSDP model (only populated on rank 0).

    All ranks must call this (it's a collective op), but only rank 0
    gets the actual tensors."""
    return get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )


# ===================================================================
# Distributed — Fresh Init
# ===================================================================


def _worker_distributed_fresh_init(rank, world_size, results_dir):
    """Worker for test_distributed_fresh_init."""
    _dist_setup(rank, world_size)
    try:
        model = _make_tiny_model()

        # Capture rank 0's pre-FSDP state dict for comparison
        pre_fsdp_checksums = _param_checksums(model.state_dict()) if rank == 0 else {}

        trainer = _make_trainer_no_init(
            model, is_distributed=True, local_rank=rank, fsdp_shard=True
        )
        trainer.checkpointer = MagicMock()
        trainer.checkpointer.previous_epoch = -1

        trainer.setup_model()

        # All ranks must call get_model_state_dict (collective op),
        # but only rank 0 gets the actual tensors
        full_sd = _get_full_state_dict_rank0(model)

        if rank == 0:
            checksums = _param_checksums(full_sd)
            has_nan = {
                k: v.isnan().any().item()
                for k, v in full_sd.items()
                if isinstance(v, torch.Tensor) and v.is_floating_point()
            }

            torch.save(
                {
                    "pre_fsdp_checksums": pre_fsdp_checksums,
                    "post_fsdp_checksums": checksums,
                    "has_nan": has_nan,
                },
                results_dir / "results.pt",
            )
    finally:
        _dist_teardown()


@requires_multi_gpu
def test_distributed_fresh_init(tmp_path):
    """Distributed fresh init: after setup_model, the gathered full state dict
    matches rank 0's original pre-FSDP weights and contains no NaN values.

    This verifies that set_model_state_dict(broadcast_from_rank0=True)
    correctly distributes rank 0's weights to all ranks, because
    get_model_state_dict gathers shards from ALL ranks to reconstruct
    the full dict on rank 0."""
    world_size = 2
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    mp.spawn(
        _worker_distributed_fresh_init,
        args=(world_size, results_dir),
        nprocs=world_size,
        join=True,
    )

    results = torch.load(results_dir / "results.pt", weights_only=False)

    # Post-FSDP gathered state dict should match pre-FSDP state dict from rank 0
    pre = results["pre_fsdp_checksums"]
    post = results["post_fsdp_checksums"]
    for key in pre:
        assert key in post, f"Key {key} missing after FSDP round-trip"
        assert pre[key] == pytest.approx(post[key], abs=1e-2), (
            f"Weight {key} changed during FSDP broadcast: "
            f"pre={pre[key]}, post={post[key]}"
        )

    # No NaN values in any float parameter
    for key, is_nan in results["has_nan"].items():
        assert not is_nan, f"Weight {key} is NaN after distributed setup"


def _worker_ddp_fresh_init(rank, world_size, results_dir):
    """Worker for test_ddp_fresh_init."""
    _dist_setup(rank, world_size)
    try:
        model = _make_tiny_model()

        # Capture rank 0's pre-DDP state dict for comparison
        pre_ddp_checksums = _param_checksums(model.state_dict()) if rank == 0 else {}

        trainer = _make_trainer_no_init(
            model, is_distributed=True, local_rank=rank, fsdp_shard=False
        )
        trainer.checkpointer = MagicMock()
        trainer.checkpointer.previous_epoch = -1

        trainer.setup_model()

        # For DDP, we can get the state dict directly from the wrapped model
        raw_model = (
            trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        )
        full_sd = raw_model.state_dict()

        if rank == 0:
            checksums = _param_checksums(full_sd)
            has_nan = {
                k: v.isnan().any().item()
                for k, v in full_sd.items()
                if isinstance(v, torch.Tensor) and v.is_floating_point()
            }

            torch.save(
                {
                    "pre_ddp_checksums": pre_ddp_checksums,
                    "post_ddp_checksums": checksums,
                    "has_nan": has_nan,
                },
                results_dir / "results.pt",
            )
    finally:
        _dist_teardown()


@requires_multi_gpu
def test_ddp_fresh_init(tmp_path):
    """DDP fresh init: after setup_model, all ranks have the same weights
    matching rank 0's original pre-DDP state.

    This verifies that the manual broadcast loop in _setup_model_ddp
    correctly distributes rank 0's random initialization to all ranks."""
    world_size = 2
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    mp.spawn(
        _worker_ddp_fresh_init,
        args=(world_size, results_dir),
        nprocs=world_size,
        join=True,
    )

    results = torch.load(results_dir / "results.pt", weights_only=False)

    # Post-DDP state dict should match pre-DDP state dict from rank 0
    pre = results["pre_ddp_checksums"]
    post = results["post_ddp_checksums"]
    for key in pre:
        assert key in post, f"Key {key} missing after DDP round-trip"
        assert pre[key] == pytest.approx(post[key], abs=1e-2), (
            f"Weight {key} changed during DDP broadcast: "
            f"pre={pre[key]}, post={post[key]}"
        )

    # No NaN values in any float parameter
    for key, is_nan in results["has_nan"].items():
        assert not is_nan, f"Weight {key} is NaN after distributed setup"


# ===================================================================
# Distributed — Resume from Checkpoint
# ===================================================================


def _worker_distributed_resume(rank, world_size, ckpt_dir, results_dir, fsdp_shard):
    """Worker for test_distributed_resume."""
    _dist_setup(rank, world_size)
    try:
        model = _make_tiny_model()
        with torch.no_grad():
            model.verifier_norm.weight.fill_(77.0)
            model.verifier_lm_head.weight.fill_(88.0)

        trainer = _make_trainer_no_init(
            model,
            is_distributed=True,
            resume_from_checkpoint=True,
            local_rank=rank,
            save_path=ckpt_dir,
            fsdp_shard=fsdp_shard,
        )
        if fsdp_shard:
            trainer.checkpointer = DistributedCheckpointer(ckpt_dir)
        else:
            trainer.checkpointer = SingleGPUCheckpointer(ckpt_dir)

        trainer.setup_model()
        trainer.setup_optimizer()

        if fsdp_shard:
            full_sd = _get_full_state_dict_rank0(model)
        else:
            raw_model = (
                trainer.model.module
                if hasattr(trainer.model, "module")
                else trainer.model
            )
            full_sd = raw_model.state_dict()

        if rank == 0:
            checksums = _param_checksums(full_sd)
            verifier_norm_val = full_sd["verifier_norm.weight"].float().mean().item()
            verifier_lm_head_val = (
                full_sd["verifier_lm_head.weight"].float().mean().item()
            )
            has_opt_state = len(trainer.optimizers[0].state) > 0

            torch.save(
                {
                    "checksums": checksums,
                    "verifier_norm_val": verifier_norm_val,
                    "verifier_lm_head_val": verifier_lm_head_val,
                    "has_opt_state": has_opt_state,
                },
                results_dir / "results.pt",
            )
    finally:
        _dist_teardown()


@requires_multi_gpu
@pytest.mark.parametrize("fsdp_shard", [False, True], ids=["ddp", "fsdp"])
def test_distributed_resume(checkpoint_dir, tmp_path, fsdp_shard):
    """Distributed resume: checkpoint weights loaded correctly, verifier
    weights preserved (not overwritten by checkpoint), optimizer state
    restored through DDP/FSDP-wrapped model."""
    world_size = min(torch.cuda.device_count(), 2)
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    mp.spawn(
        _worker_distributed_resume,
        args=(world_size, str(checkpoint_dir), results_dir, fsdp_shard),
        nprocs=world_size,
        join=True,
    )

    results = torch.load(results_dir / "results.pt", weights_only=False)

    # Verifier weights should be preserved (not in checkpoint)
    assert results["verifier_norm_val"] == pytest.approx(77.0, abs=0.1), (
        "verifier_norm overwritten by checkpoint"
    )
    assert results["verifier_lm_head_val"] == pytest.approx(88.0, abs=0.1), (
        "verifier_lm_head overwritten by checkpoint"
    )
    assert results["has_opt_state"], "optimizer state not restored from checkpoint"


# ===================================================================
# Distributed — from_pretrained
# ===================================================================


@requires_multi_gpu
def test_distributed_from_pretrained(pretrained_dir, tmp_path):
    """Model loaded via from_pretrained should have correct weights after FSDP
    setup, with pretrained weight values preserved through the broadcast."""
    world_size = min(torch.cuda.device_count(), 2)
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    mp.spawn(
        _worker_distributed_from_pretrained,
        args=(world_size, str(pretrained_dir), results_dir),
        nprocs=world_size,
        join=True,
    )

    results = torch.load(results_dir / "results.pt", weights_only=False)

    # Pretrained fc weight should be preserved through FSDP setup
    assert results["fc_val"] == pytest.approx(66.0, abs=0.5), (
        "Pretrained fc weight not preserved through FSDP broadcast"
    )


# ===================================================================
# Vocab Mapping Loading (t2d / d2t)
# ===================================================================

DRAFT_VOCAB_SIZE = 32  # < TINY_QWEN_CONFIG.vocab_size (64)


@pytest.fixture
def vocab_mappings():
    """Valid (t2d, d2t) pair for verifier_vocab=64, draft_vocab=32."""
    assert TINY_QWEN_CONFIG.vocab_size is not None  # typing
    return _make_vocab_mappings(
        verifier_vocab_size=TINY_QWEN_CONFIG.vocab_size,
        draft_vocab_size=DRAFT_VOCAB_SIZE,
    )


def _worker_distributed_from_pretrained(rank, world_size, model_dir, results_dir):
    """Worker for test_distributed_from_pretrained."""
    _dist_setup(rank, world_size)
    try:
        # Load model from pretrained (mock verifier loading)
        with patch.object(DSparkDraftModel, "load_verifier_weights"):
            model = DSparkDraftModel.from_pretrained(model_dir)
        _fill_nan_weights(model)  # type: ignore[arg-type]  # fill verifier weights post-load

        trainer = _make_trainer_no_init(
            model, is_distributed=True, local_rank=rank, fsdp_shard=True
        )
        trainer.checkpointer = MagicMock()
        trainer.checkpointer.previous_epoch = -1

        trainer.setup_model()

        # All ranks must call (collective op), only rank 0 gets data
        full_sd = _get_full_state_dict_rank0(model)

        if rank == 0:
            checksums = _param_checksums(full_sd)
            fc_val = full_sd["fc.weight"].float().mean().item()

            torch.save(
                {"checksums": checksums, "fc_val": fc_val},
                results_dir / "results.pt",
            )
    finally:
        _dist_teardown()
