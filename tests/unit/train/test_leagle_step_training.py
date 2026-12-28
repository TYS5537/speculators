"""LEAGLE grows one physical decoder stack per independent training stage."""

import json

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from speculators.models.metrics import resolve_training_loss
from speculators.train import checkpointer, cli, distributed
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args
from speculators.train.optimizers import split_named_params_for_muon
from tests.unit.evaluate.test_leagle_offline_eval import make_real_models
from tests.unit.models.test_leagle_training_diagnostics import packed_batch


@pytest.mark.parametrize("parse", [parse_train_args, TrainConfig.resolve])
def test_independent_options(parse):
    args = ["--verifier-name-or-path", "model", "--independent-decoders"]
    with pytest.raises(SystemExit):
        parse([*args[:-1], "--speculator-type", "leagle", "--independent-fusion"])
    with pytest.raises(SystemExit):
        parse([*args, "--speculator-type", "dspark"])
    args += ["--speculator-type", "leagle"]
    parsed = parse(args)
    assert getattr(parsed, "loss", parsed).ttt_steps == 1
    assert not getattr(parsed, "draft", parsed).independent_fusion
    assert getattr(parsed, "draft", parsed).copy_previous_decoder
    parsed = parse([*args, "--independent-fusion"])
    assert getattr(parsed, "draft", parsed).independent_fusion
    for flags in (
        ["--ttt-steps", "2"],
        ["--leagle-block-size", "2"],
        ["--leagle-loop-hs-loss"],
        ["--candidate-rerank"],
        ["--independent-heads", "--no-candidate-head"],
        ["--independent-heads", "--candidate-rerank"],
        ["--candidate-head-only", "--from-pretrained", "model"],
    ):
        with pytest.raises(SystemExit):
            parse([*args, *flags])
    parsed = parse([*args, "--independent-heads"])
    draft = getattr(parsed, "draft", parsed)
    assert draft.independent_heads
    assert draft.candidate_head
    assert not draft.candidate_rerank
    low_rank = ["--independent-heads", "--candidate-head", "--no-candidate-rerank"]
    with pytest.raises(SystemExit):
        parse(
            [
                "--verifier-name-or-path",
                "model",
                "--speculator-type",
                "leagle",
                *low_rank,
            ]
        )
    parsed = parse([*args, *low_rank])
    assert getattr(parsed, "draft", parsed).independent_heads
    with pytest.raises(SystemExit):
        parse([*args, "--leagle-joint-training"])
    parsed = parse(
        [
            *args,
            "--leagle-joint-training",
            "--from-pretrained",
            "draft",
            "--ttt-steps",
            "2",
            "--no-copy-previous-decoder",
        ]
    )
    draft = getattr(parsed, "draft", parsed)
    assert draft.leagle_joint_training
    assert not draft.copy_previous_decoder


@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("joint", [False, True])
def test_independent_stages_copy_the_last_trained_stack(tmp_path, fusion, joint):
    target, _ = make_real_models(reduced=False)
    verifier, first, second, third = (
        tmp_path / name for name in ("verifier", "first", "second", "third")
    )
    target.save_pretrained(verifier)

    def initialize(destination, *flags):
        cfg = TrainConfig.resolve(
            [
                "--verifier-name-or-path",
                str(verifier),
                "--speculator-type",
                "leagle",
                "--save-path",
                str(destination),
                "--draft-attn-impl",
                "sdpa",
                "--no-resume-from-checkpoint",
                "--dry-run",
                *flags,
            ]
        )
        cli.main(cfg)
        return load_file(destination / "model.safetensors")

    source = initialize(
        first,
        "--independent-decoders",
        *(["--independent-fusion"] if fusion else []),
        "--mask-token-id",
        "0",
        "--target-layer-ids",
        "1",
        "2",
    )
    flags = ["--from-pretrained", str(first)]
    for invalid in (
        ["--ttt-steps", "3"],
        ["--leagle-joint-training", "--ttt-steps", "1"],
        ["--leagle-joint-training", "--ttt-steps", "3"],
        ["--no-independent-decoders"],
        ["--leagle-loop-hs-loss"],
        ["--leagle-block-size", "2", "--ttt-steps", "2"],
    ):
        with pytest.raises(ValueError):
            initialize(second, *flags, *invalid)
    policy = ["--leagle-joint-training"] if joint else []
    weights = initialize(second, *flags, "--ttt-steps", "2", *policy)
    for name, value in source.items():
        torch.testing.assert_close(weights[name], value, atol=0, rtol=0)
        if name.startswith("layers."):
            copied = name.replace("layers.", "step_decoders.0.")
            torch.testing.assert_close(weights[copied], value, atol=0, rtol=0)
    if fusion:
        for layer in (
            "fc",
            "hidden_norm",
            "embed_norm",
            "state_norm",
            "input_fc",
            "norm",
        ):
            torch.testing.assert_close(
                weights[f"step_fusions.0.{layer}.weight"],
                source[f"{layer}.weight"],
                atol=0,
                rtol=0,
            )
    # Simulate a learned change after the second position was initialized.
    weights = {k: v.clone() for k, v in weights.items()}
    name = "step_decoders.0.0.mlp.up_proj.weight"
    weights[name].fill_(1)
    if fusion:
        weights["step_fusions.0.fc.weight"].fill_(0.25)
    save_file(weights, second / "model.safetensors")
    flags = ["--from-pretrained", str(second)]
    for horizon in ("1", "4"):
        with pytest.raises(ValueError, match="leagle-joint-training|exactly one"):
            initialize(third, *flags, "--ttt-steps", horizon, "--leagle-joint-training")
    with pytest.raises(ValueError, match="independent-fusion"):
        initialize(
            third,
            *flags,
            "--ttt-steps",
            "3",
            "--independent-decoders",
            "--no-independent-fusion" if fusion else "--independent-fusion",
        )
    with pytest.raises(ValueError, match="exactly one"):
        initialize(third, *flags, "--ttt-steps", "1")
    result = initialize(third, *flags, "--ttt-steps", "3", *policy)
    torch.testing.assert_close(
        result["step_decoders.1.0.mlp.up_proj.weight"], weights[name]
    )
    metadata = json.loads((third / "config.json").read_text(encoding="utf-8"))
    assert metadata["independent_decoders"]
    assert metadata.get("independent_fusion", False) is fusion
    if fusion:
        torch.testing.assert_close(
            result["step_fusions.1.fc.weight"], weights["step_fusions.0.fc.weight"]
        )
    assert metadata["num_step_decoders"] == 3
    assert (
        metadata["speculators_config"]["proposal_methods"][0]["speculative_tokens"] == 3
    )
    manifest = TrainConfig.resolve(["--config", str(third / "run.yaml")])
    assert manifest.draft.independent_decoders
    assert manifest.draft.independent_fusion is fusion
    assert manifest.draft.leagle_joint_training is joint
    assert manifest.loss.ttt_steps == 3


@pytest.mark.parametrize("joint", [False, True])
def test_fresh_position_preserves_the_trained_decoder(tmp_path, joint):
    target, draft = make_real_models(
        num_step_decoders=1,
        independent_fusion=True,
        independent_heads=True,
        candidate_head=True,
        candidate_rerank=False,
        reduced=False,
    )
    verifier, source, output = (
        tmp_path / name for name in ("verifier", "source", "output")
    )
    target.save_pretrained(verifier)
    # Mark even the RMSNorm weights, which would otherwise start at one in both.
    with torch.no_grad():
        for parameter in draft.parameters():
            if parameter.requires_grad:
                parameter.fill_(0.25)
    draft.bfloat16().save_pretrained(source)
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            str(verifier),
            "--from-pretrained",
            str(source),
            "--no-resume-from-checkpoint",
            "--save-path",
            str(output),
            "--ttt-steps",
            "2",
            "--no-copy-previous-decoder",
            *(["--leagle-joint-training"] if joint else []),
            "--dry-run",
        ]
    )
    cli.main(cfg)
    manifest = TrainConfig.resolve(["--config", str(output / "run.yaml")])
    assert not manifest.draft.copy_previous_decoder
    assert manifest.draft.leagle_joint_training is joint
    original = load_file(source / "model.safetensors")
    weights = load_file(output / "model.safetensors")
    for key, value in original.items():
        assert torch.equal(weights[key], value), key
    added = weights.keys() - original.keys()
    assert {key.split(".")[0] for key in added} == {
        "step_decoders",
        "step_fusions",
        "step_heads",
    }
    for key in added:
        value = weights[key]
        if key.endswith("norm.weight"):
            assert torch.all(value == 1), key
        else:
            assert torch.isfinite(value).all(), key
            assert value.std() > 0, key


@pytest.mark.parametrize("positions", [None, 1, 2])
def test_joint_training_without_growth_requires_multistep_weights(tmp_path, positions):
    _, draft = make_real_models(num_step_decoders=positions)
    source = tmp_path / "source"
    if positions == 2:
        draft.config.save_pretrained(source)
    else:
        draft.save_pretrained(source)
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "model",
            "--from-pretrained",
            str(source),
            "--no-resume-from-checkpoint",
            "--save-path",
            str(tmp_path / "out"),
            "--leagle-joint-training",
            "--dry-run",
        ]
    )
    with pytest.raises(ValueError, match="leagle-joint-training"):
        cli.main(cfg)
    assert not (tmp_path / "out" / "run.yaml").exists()


def test_expansion_requires_trained_independent_weights(tmp_path):
    target, draft = make_real_models(num_step_decoders=1, reduced=False)
    verifier, source = tmp_path / "verifier", tmp_path / "draft"
    target.save_pretrained(verifier)
    draft.config.save_pretrained(source)
    args = [
        "--verifier-name-or-path",
        str(verifier),
        "--speculator-type",
        "leagle",
        "--save-path",
        str(tmp_path / "out"),
        "--from-pretrained",
        str(source),
        "--independent-decoders",
        "--ttt-steps",
        "2",
        "--no-resume-from-checkpoint",
        "--dry-run",
    ]
    with pytest.raises(ValueError, match="requires trained weights"):
        cli.main(TrainConfig.resolve(args))
    assert not (tmp_path / "out" / "run.yaml").exists()
    cli.main(TrainConfig.resolve([*args, "--ttt-steps", "1"]))
    assert (tmp_path / "out" / "model.safetensors").exists()
    draft.config.independent_decoders = False
    draft.save_pretrained(source)
    with pytest.raises(ValueError, match="independent-decoders"):
        cli.main(TrainConfig.resolve(args))


def test_stage_one_resume_cannot_enable_independent_fusion(tmp_path):
    _, draft = make_real_models(num_step_decoders=1)
    draft.save_pretrained(tmp_path / "0")
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "model",
            "--save-path",
            str(tmp_path),
            "--resume-from-checkpoint",
            "--independent-decoders",
            "--independent-fusion",
        ]
    )
    with pytest.raises(ValueError, match="independent-fusion"):
        cli.main(cfg)
    assert not (tmp_path / "run.yaml").exists()


@pytest.mark.parametrize("heads", [False, True])
def test_saved_low_rank_output_policy_and_projection_copy(tmp_path, heads):
    target, draft = make_real_models(
        num_step_decoders=2,
        candidate_head=True,
        candidate_rerank=False,
        independent_heads=heads,
    )
    verifier, source, output = (
        tmp_path / name for name in ("verifier", "source", "output")
    )
    target.save_pretrained(verifier)
    if heads:
        with torch.no_grad():
            draft.step_heads[0].down_proj.weight.fill_(0.5)
            draft.step_heads[0].up_proj.weight.fill_(0.25)
    draft.save_pretrained(source)
    args = [
        "--verifier-name-or-path",
        str(verifier),
        "--from-pretrained",
        str(source),
        "--no-resume-from-checkpoint",
        "--save-path",
        str(output),
        "--draft-attn-impl",
        "sdpa",
        "--leagle-numerical-optimizations",
        "--ttt-steps",
        "3",
        "--dry-run",
    ]
    for invalid in (
        ["--no-independent-heads" if heads else "--independent-heads"],
        ["--candidate-head-rank", "2"],
        ["--no-candidate-head"],
        ["--candidate-rerank"],
    ):
        with pytest.raises(ValueError, match="conflicts with the checkpoint"):
            cli.main(TrainConfig.resolve([*args, *invalid]))
    assert not (output / "run.yaml").exists()
    cli.main(TrainConfig.resolve(args))
    manifest = TrainConfig.resolve(["--config", str(output / "run.yaml")])
    assert manifest.draft.independent_heads is heads
    assert manifest.draft.candidate_head
    assert not manifest.draft.candidate_rerank
    assert manifest.draft.candidate_head_rank == 4
    assert manifest.draft.candidate_head_top_k == 3
    assert manifest.draft.candidate_head_chunk_size == 2
    assert not manifest.trainer.leagle_stream_main_loss
    weights = load_file(output / "model.safetensors")
    if not heads:
        assert not any(key.startswith("step_heads.") for key in weights)
        return
    for projection, value in (("down_proj", 0.5), ("up_proj", 0.25)):
        original = weights[f"step_heads.0.{projection}.weight"]
        assert torch.all(original == value)
        assert torch.equal(original, weights[f"step_heads.1.{projection}.weight"])
        assert not torch.equal(original, weights[f"candidate_head.{projection}.weight"])


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU DDP")
@pytest.mark.parametrize("joint", [False, True])
def test_independent_heads_ddp_gradients_and_muon_groups(tmp_path, joint):
    if dist.is_initialized():
        pytest.skip("requires a dedicated process group")
    _, model = make_real_models(
        num_step_decoders=3,
        independent_fusion=True,
        independent_heads=True,
        candidate_head=True,
        candidate_rerank=False,
        reduced=False,
    )
    model.prepare_step_decoder_training(joint=joint)
    model.train()
    store = dist.FileStore(str(tmp_path / "head-store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    try:
        wrapped = torch.nn.parallel.DistributedDataParallel(model)
        active = [model.head_for_step(i) for i in (range(3) if joint else [2])]
        expected = {p for head in active for p in head.parameters()}
        for recipe in ("legacy", "upstream"):
            _, adamw = split_named_params_for_muon(wrapped, training_recipe=recipe)
            assert expected <= {p for _, p in adamw}
        inputs = packed_batch()
        # The next DDP forward checks that every trainable gradient was reduced.
        for collect in (False, True):
            wrapped.zero_grad(set_to_none=True)
            _, loss, _ = wrapped(
                **inputs,
                ttt_steps=3,
                collect_metrics=collect,
                loss_config=resolve_training_loss(
                    '{"ce":0.1,"tv":0.9}', loss_implementation="eager"
                ),
                leagle_chunked_loss=True,
                leagle_loss_chunk_size=2,
            )
            loss.backward()
            for step in range(3):
                for parameter in model.head_for_step(step).parameters():
                    if parameter in expected:
                        assert parameter.grad is not None
                        assert torch.count_nonzero(parameter.grad) > 0
                    else:
                        assert parameter.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("positions", "fusion", "key"),
    [
        (1, False, "layers.0.mlp.up_proj.weight"),
        (2, False, "step_decoders.1.0.mlp.up_proj.weight"),
        (2, False, "step_fusions.0.fc.weight"),
        (2, True, "step_fusions.0.input_fc.weight"),
        (2, True, "hidden_norm.weight"),
    ],
)
def test_resume_checks_decoder_keys_before_non_strict_load(
    tmp_path, monkeypatch, positions, fusion, key
):
    _, draft = make_real_models(num_step_decoders=positions, independent_fusion=fusion)
    stage = tmp_path / "0"
    stage.mkdir()
    weights = draft.state_dict()
    if key in weights:
        del weights[key]
    else:
        weights[key] = torch.ones(1)
    save_file(weights, stage / "model.safetensors")
    monkeypatch.setattr(checkpointer, "get_current_device", lambda: "cpu")
    with pytest.raises(ValueError, match="Incompatible LEAGLE step decoder weights"):
        checkpointer.SingleGPUCheckpointer(tmp_path).load_model_state_dict(draft)


def test_fsdp_wraps_every_independent_stack(monkeypatch):
    _, draft = make_real_models(layers=2, num_step_decoders=3)
    wrapped = []
    monkeypatch.setattr(
        distributed, "fully_shard", lambda module, **_: wrapped.append(module)
    )
    distributed.apply_fully_sharded(draft)
    assert wrapped == [
        *draft.layers,
        *draft.step_decoders[0],
        *draft.step_decoders[1],
        draft,
    ]
