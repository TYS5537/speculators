"""Frozen-backbone candidate training can also distil the latent feedback MLP."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from speculators.train import checkpointer
from speculators.train.config import TrainConfig
from speculators.train.optimizers import build_optimizers
from tests.unit.evaluate.test_leagle_offline_eval import save_fixture
from tests.unit.models.test_leagle import batch

from .test_leagle_candidate_stage_two import flags, load_stage_two


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(216)
    torch.set_num_threads(1)


def stage_two(source, verifier, *extra):
    return load_stage_two(TrainConfig.resolve([*flags(source, verifier), *extra]))


@pytest.mark.parametrize(
    ("source_latent", "optimizer"), [(False, "adamw"), (True, "muon")]
)
def test_stage_two_converts_and_updates_both_heads_then_reloads(
    tmp_path, source_latent, optimizer
):
    evaluation = save_fixture(tmp_path)
    source = Path(evaluation.draft_model)
    if source_latent:
        path = source / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["latent_rollout"] = True
        path.write_text(json.dumps(config), encoding="utf-8")
    model, args = stage_two(
        source,
        evaluation.verifier_model,
        "--leagle-latent-feedback",
        "distilled",
        "--leagle-feedback-rank",
        "4",
        "--candidate-head-init",
        "random",
        "--optimizer",
        optimizer,
    )
    model.train()
    assert model.config.latent_rollout
    assert model.config.latent_feedback == "distilled"
    assert model.feedback_mlp.training
    assert model.candidate_head.training
    assert not model.layers.training
    previous = {name: p.detach().clone() for name, p in model.named_parameters()}
    head_names = ("feedback_mlp.", "candidate_head.")
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {name for name in previous if name.startswith(head_names)}
    optimizers = build_optimizers(model, args)
    groups = [
        {id(p) for p in parameters} for parameters in model.gradient_clip_groups()
    ]
    assert groups == [
        {id(p) for p in model.candidate_head.parameters()},
        {id(p) for p in model.feedback_mlp.parameters()},
    ]
    assert set.union(*groups) == {
        id(p)
        for opt in optimizers
        for group in opt.param_groups
        for p in group["params"]
    }
    train_kwargs, _ = model.get_trainer_kwargs(**vars(args))
    inputs = batch(8)
    inputs["loss_mask"] = torch.ones_like(inputs["input_ids"])
    _, loss, _ = model(**inputs, **train_kwargs)
    loss.backward()
    for prefix in head_names:
        grads = [
            p.grad for name, p in model.named_parameters() if name.startswith(prefix)
        ]
        assert all(grad is not None and grad.isfinite().all() for grad in grads)
        assert any(grad.count_nonzero() for grad in grads)
    for opt in optimizers:
        opt.step()
    changed = {
        name
        for name, p in model.named_parameters()
        if not torch.equal(p, previous[name])
    }
    assert changed <= trainable
    assert all(
        any(name.startswith(prefix) for name in changed) for prefix in head_names
    )
    output = tmp_path / "joint-heads"
    model.save_pretrained(output)
    restored, _ = stage_two(output, evaluation.verifier_model)
    assert restored.config.latent_feedback == "distilled"
    torch.testing.assert_close(
        model.state_dict(), restored.state_dict(), rtol=0, atol=0
    )
    assert {
        name for name, p in restored.named_parameters() if p.requires_grad
    } == trainable


def test_joint_training_rejects_corrupted_feedback_head(tmp_path, monkeypatch):
    evaluation = save_fixture(tmp_path)
    model, _ = stage_two(
        evaluation.draft_model,
        evaluation.verifier_model,
        "--leagle-latent-feedback",
        "distilled",
        "--leagle-feedback-rank",
        "4",
    )
    output = tmp_path / "0"
    model.save_pretrained(output)
    monkeypatch.setattr(checkpointer, "get_current_device", lambda: "cpu")
    loaders = [
        checkpointer.SingleGPUCheckpointer(tmp_path),
        checkpointer.DistributedCheckpointer(tmp_path),
    ]
    weights = load_file(output / "model.safetensors")
    name = next(name for name in weights if name.startswith("feedback_mlp."))
    value = weights.pop(name)
    save_file(weights, output / "model.safetensors")
    with pytest.raises(ValueError, match="missing compatible feedback MLP"):
        stage_two(output, evaluation.verifier_model)
    for loader in loaders:
        with pytest.raises(ValueError, match="missing compatible feedback_mlp"):
            loader.load_model_state_dict(model)
    weights[name] = torch.full_like(value, float("nan"))
    save_file(weights, output / "model.safetensors")
    with pytest.raises(ValueError, match="non-finite"):
        stage_two(output, evaluation.verifier_model)
    for loader in loaders:
        with pytest.raises(ValueError, match="non-finite"):
            loader.load_model_state_dict(model)
    weights[name] = value
    weights["feedback_mlp.extra.weight"] = value.clone()
    save_file(weights, output / "model.safetensors")
    for loader in loaders:
        with pytest.raises(ValueError, match="Unexpected feedback MLP"):
            loader.load_model_state_dict(model)
