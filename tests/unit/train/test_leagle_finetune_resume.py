"""A finetune must resume from its own training bundle after the initializer moves."""

import json

import pytest
import torch
from torch.utils.data import DataLoader

from speculators.train import checkpointer, cli, trainer
from speculators.train.config import TrainConfig
from tests.unit.evaluate.test_leagle_offline_eval import make_real_models


@pytest.mark.parametrize(
    ("batches_per_epoch", "checkpoint", "epoch", "local_step"),
    [(3, "interrupted", 0, 1), (1, "0", 1, 0)],
)
@pytest.mark.parametrize("block_size", [1, 3])
def test_resume_finetune_without_original_checkpoint(
    tmp_path, monkeypatch, batches_per_epoch, checkpoint, epoch, local_step, block_size
):
    target, draft = make_real_models(loops=2, reduced=True)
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
        weight = instance.model.input_fc.weight
        if block_size > 1:
            weight = instance.model.block_head.up.weight
        optimizer = instance.optimizers[0]
        scheduler = instance.schedulers[0]
        if instance.resume_from_checkpoint:
            assert instance.checkpointer.prev_path == stage / checkpoint
            assert instance.current_epoch == epoch
            assert instance._resume_local_step == local_step
            assert instance.global_step == 1
            assert instance.config.train_call_kwargs["ttt_steps"] == 15
            assert (
                instance.model.config.speculators_config.proposal_methods[
                    0
                ].speculative_tokens
                == 15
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
            "--ttt-steps",
            "15",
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
    # Older exports retained the initializer's proposal length in config.json.
    checkpoint_config = stage / checkpoint / "config.json"
    metadata = json.loads(checkpoint_config.read_text(encoding="utf-8"))
    metadata["speculators_config"]["proposal_methods"][0]["speculative_tokens"] = 7
    checkpoint_config.write_text(json.dumps(metadata), encoding="utf-8")

    manifest = ["--config", str(stage / "run.yaml")]
    assert TrainConfig.resolve(manifest).draft.leagle_block_size == block_size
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
