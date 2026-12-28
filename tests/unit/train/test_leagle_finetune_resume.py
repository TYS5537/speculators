"""A finetune must resume from its own training bundle after the initializer moves."""

import json

import pytest
import torch
from torch.utils.data import DataLoader

from speculators.train import checkpointer, cli, trainer
from speculators.train.config import TrainConfig
from tests.unit.evaluate.test_leagle_offline_eval import make_real_models


def _tracked_weight(model, optimizer, independent, steps, joint):
    assert model.leagle_joint_training is joint
    if independent:
        assert model.config.num_step_decoders == steps
        if joint:
            trainable = set(optimizer.param_groups[0]["params"])
            assert trainable == {p for p in model.parameters() if p.requires_grad}
            assert set(model.layers.parameters()) <= trainable
            assert set(model.step_decoders.parameters()) <= trainable
            assert set(model.step_fusions.parameters()) <= trainable
            assert (
                model.input_fc.weight.requires_grad is model.config.independent_fusion
            )
            if model.config.independent_heads:
                assert set(model.candidate_head.parameters()) <= trainable
                assert set(model.step_heads.parameters()) <= trainable
                return model.candidate_head.down_proj.weight
            return model.layers[0].mlp.up_proj.weight
        last = model.step_decoders[-1]
        expected = set(last.parameters())
        weight = last[0].mlp.up_proj.weight
        if model.config.independent_fusion:
            expected.update(model.step_fusions[-1].parameters())
            weight = model.step_fusions[-1].input_fc.weight
        if model.config.independent_heads:
            expected.update(model.step_heads[-1].parameters())
            weight = model.step_heads[-1].up_proj.weight
        assert set(optimizer.param_groups[0]["params"]) == expected
        assert not model.input_fc.weight.requires_grad
        return weight
    if model.config.leagle_block_size > 1:
        return model.block_head.up.weight
    return model.input_fc.weight


def _run_joint_growth_step(instance, run_training):
    """Both the existing decoder and its new copy must update across resume."""
    previous = instance.model.layers[0].mlp.up_proj.weight
    added = instance.model.step_decoders[0][0].mlp.up_proj.weight
    assert previous.data_ptr() != added.data_ptr()
    if not instance.resume_from_checkpoint:
        torch.testing.assert_close(previous, added, rtol=0, atol=0)
    before = {p: p.detach().clone() for p in (previous, added)}
    run_training(instance)
    for param, initial in before.items():
        assert not torch.equal(param, initial)
        state = instance.optimizers[0].state[param]
        assert state["step"].item() == instance.global_step
        assert torch.count_nonzero(state["exp_avg"]) > 0


@pytest.mark.parametrize(
    ("batches_per_epoch", "checkpoint", "epoch", "local_step"),
    [(3, "interrupted", 0, 1), (1, "0", 1, 0)],
)
@pytest.mark.parametrize(
    ("block_size", "independent", "fusion", "joint_from", "heads"),
    [
        (1, False, False, None, False),
        (3, False, False, None, False),
        (1, True, False, None, False),
        (1, True, True, None, False),
        (1, True, False, 2, False),
        (1, True, True, 2, False),
        (1, True, False, None, True),
        (1, True, True, None, True),
        (1, True, True, 2, True),
        pytest.param(1, True, True, 1, True, id="grow-joint-1-to-2"),
    ],
)
def test_resume_finetune_without_original_checkpoint(
    tmp_path,
    monkeypatch,
    batches_per_epoch,
    checkpoint,
    epoch,
    local_step,
    block_size,
    independent,
    fusion,
    joint_from,
    heads,
):
    steps = 2 if independent else 15
    joint = joint_from is not None
    grow_joint = joint and joint_from < steps
    target, draft = make_real_models(
        loops=2,
        reduced=True,
        num_step_decoders=joint_from or (1 if independent else None),
        independent_fusion=fusion and joint,
        candidate_head=heads,
        candidate_rerank=not heads,
        independent_heads=heads and joint,
    )
    verifier, source, stage = (
        tmp_path / part for part in ("verifier", "draft", "stage")
    )
    target.save_pretrained(verifier)
    draft.save_pretrained(source)
    batch = {
        "hidden_states": torch.randn(1, 18, 32, dtype=torch.bfloat16),
        "verifier_last_hidden_states": torch.randn(1, 18, 16, dtype=torch.bfloat16),
        "input_ids": torch.arange(18).unsqueeze(0),
        "document_ids": torch.zeros(1, 18, dtype=torch.long),
        "loss_mask": torch.ones(1, 18),
        "position_ids": torch.arange(1, 19).unsqueeze(0),
    }
    loader = DataLoader([batch] * batches_per_epoch, batch_size=None)
    monkeypatch.setattr(cli, "create_train_val_loaders", lambda **_: (loader, None))
    monkeypatch.setattr(trainer, "get_local_rank", lambda: torch.device("cpu"))
    monkeypatch.setattr(checkpointer, "get_current_device", lambda: "cpu")

    run_training = trainer.Trainer.run_training
    saved = {}

    def run_on_cpu(instance):
        instance.device_type = "cpu"
        assert instance.model.config.leagle_block_size == block_size
        optimizer = instance.optimizers[0]
        scheduler = instance.schedulers[0]
        weight = _tracked_weight(instance.model, optimizer, independent, steps, joint)
        if instance.resume_from_checkpoint:
            assert instance.checkpointer.prev_path == stage / checkpoint
            assert instance.current_epoch == epoch
            assert instance._resume_local_step == local_step
            assert instance.global_step == 1
            assert instance.config.train_call_kwargs["ttt_steps"] == steps
            assert (
                instance.model.config.speculators_config.proposal_methods[
                    0
                ].speculative_tokens
                == steps
            )
            assert weight.dtype == torch.float32
            torch.testing.assert_close(weight, saved["weight"], rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    optimizer.state[weight][key], saved[key], rtol=0, atol=0
                )
            assert optimizer.state[weight]["step"].item() == 1
            assert scheduler.state_dict() == saved["scheduler"]
            assert optimizer.param_groups[0]["lr"] == saved["lr"]

        if grow_joint:
            _run_joint_growth_step(instance, run_training)
        else:
            run_training(instance)
        if not instance.resume_from_checkpoint:
            # Trainer checkpoint tensors are serialized in BF16.
            saved["weight"] = weight.detach().bfloat16().float()
            for key in ("exp_avg", "exp_avg_sq"):
                saved[key] = optimizer.state[weight][key].bfloat16().float()
                assert torch.count_nonzero(saved[key]) > 0
            saved["scheduler"] = scheduler.state_dict()
            saved["lr"] = optimizer.param_groups[0]["lr"]
        else:
            assert instance.global_step == optimizer.state[weight]["step"].item() == 2

    monkeypatch.setattr(trainer.Trainer, "run_training", run_on_cpu)
    cfg = TrainConfig.resolve(
        [
            "--speculator-type",
            "leagle",
            "--from-pretrained",
            str(source),
            "--verifier-name-or-path",
            str(verifier),
            "--save-path",
            str(stage),
            "--data-path",
            str(tmp_path),
            "--draft-attn-impl",
            "sdpa",
            "--no-resume-from-checkpoint",
            *(["--leagle-joint-training"] if joint else []),
            *(["--ttt-steps", str(steps)] if joint_from != steps else []),
            *(["--independent-decoders"] if independent and not joint else []),
            *(["--independent-fusion"] if fusion and not joint else []),
            *(["--independent-heads"] if heads and not joint else []),
            *(["--leagle-stream-main-loss"] if heads else []),
            *(["--leagle-block-size", str(block_size)] if block_size > 1 else []),
            "--epochs",
            "2",
            "--optimizer",
            "adamw",
            "--lr",
            "0.001",
            "--scheduler-type",
            "linear",
            "--scheduler-total-steps",
            "4",
            "--scheduler-warmup-steps",
            "0",
            "--loss-implementation",
            "legacy",
            "--loss-fn",
            "ce",
            "--max-steps",
            "1",
        ]
    )
    cli.main(cfg)
    source.rename(tmp_path / "archived-initializer")
    if not independent:
        # Older exports retained the initializer's proposal length in config.json.
        checkpoint_config = stage / checkpoint / "config.json"
        metadata = json.loads(checkpoint_config.read_text(encoding="utf-8"))
        metadata["speculators_config"]["proposal_methods"][0]["speculative_tokens"] = 7
        checkpoint_config.write_text(json.dumps(metadata), encoding="utf-8")

    manifest = ["--config", str(stage / "run.yaml")]
    saved_draft = TrainConfig.resolve(manifest).draft
    assert saved_draft.leagle_block_size == block_size
    assert saved_draft.independent_decoders is independent
    assert saved_draft.independent_fusion is fusion
    assert saved_draft.independent_heads is heads
    assert saved_draft.leagle_joint_training is joint
    if independent:
        with pytest.raises(ValueError, match="ttt-steps"):
            cli.main(
                TrainConfig.resolve(
                    [*manifest, "--resume-from-checkpoint", "--ttt-steps", "3"]
                )
            )
        field = "independent-fusion" if fusion else "independent-decoders"
        with pytest.raises(ValueError, match=field):
            cli.main(
                TrainConfig.resolve(
                    [*manifest, "--resume-from-checkpoint", f"--no-{field}"]
                )
            )
        toggle = "--no-leagle-joint-training" if joint else "--leagle-joint-training"
        with pytest.raises(ValueError, match="leagle-joint-training"):
            cli.main(
                TrainConfig.resolve([*manifest, "--resume-from-checkpoint", toggle])
            )
    if block_size > 1:
        with pytest.raises(ValueError, match="leagle_block_size"):
            cli.main(
                TrainConfig.resolve(
                    [*manifest, "--resume-from-checkpoint", "--leagle-block-size", "2"]
                )
            )
    cli.main(
        TrainConfig.resolve([*manifest, "--resume-from-checkpoint", "--max-steps", "2"])
    )
    assert TrainConfig.resolve(manifest).draft.from_pretrained == str(source)
    latest = checkpointer.SingleGPUCheckpointer(stage).prev_path
    state = json.loads((latest / "training_state.json").read_text(encoding="utf-8"))
    assert state["global_step"] == 2
    assert state.get("leagle_joint_training", False) is joint
    metadata = json.loads((latest / "config.json").read_text(encoding="utf-8"))
    assert "leagle_joint_training" not in metadata
