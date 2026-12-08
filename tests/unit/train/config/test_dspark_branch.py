"""DSpark-only CLI and YAML configuration contracts."""

import json

import pytest

from speculators.train import legacy_cli
from speculators.train.config import TrainConfig
from tests.standalone.test_qwen4b_bestarch_scripts import training_arguments


def test_bs15_script_resolves_without_changing_recipe():
    args = training_arguments()
    typed = TrainConfig.resolve(args).flatten()
    legacy_args = list(args)
    for option in ("--training-recipe", "--loss-implementation"):
        index = legacy_args.index(option)
        del legacy_args[index : index + 2]
    legacy = vars(legacy_cli.parse_train_args(legacy_args))
    for values in (typed, legacy):
        assert values["speculator_type"] == "dspark"
        assert values["block_size"] == 15
        assert values["num_layers"] == 5
        assert values["max_anchors"] == 512
        assert values["lr"] == pytest.approx(6e-4)
        loss = values["loss_fn"]
        assert (json.loads(loss) if isinstance(loss, str) else loss) == {
            "ce": 0.1,
            "tv": 0.9,
        }
    assert typed["dflash_decay_gamma"] == 15


def test_dspark_config_round_trip(tmp_path):
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "dummy",
            "--speculator-type",
            "dspark",
            "--block-size",
            "15",
            "--num-layers",
            "5",
        ]
    )
    path = tmp_path / "run.yaml"
    path.write_text(cfg.dump_yaml(), encoding="utf-8")
    restored = TrainConfig.resolve(["--config", str(path)])
    assert restored.flatten() == cfg.flatten()


@pytest.mark.parametrize(
    "algorithm", ["dflash", "eagle3", "leagle", "mmuse", "dflash2", "mtp", "peagle"]
)
def test_other_algorithms_are_rejected(algorithm):
    with pytest.raises((SystemExit, ValueError)):
        TrainConfig.resolve(
            ["--verifier-name-or-path", "dummy", "--speculator-type", algorithm]
        )
    with pytest.raises((SystemExit, ValueError)):
        legacy_cli.parse_train_args(
            ["--verifier-name-or-path", "dummy", "--speculator-type", algorithm]
        )


_REMOVED_EXPERIMENT_OPTIONS = [
    ("adaptive_loss", "ssal"),
    ("adaptive_loss", "cat"),
    ("ssal_curriculum", True),
    ("ssal_curriculum_start", 0.1),
    ("ssal_curriculum_end", 0.6),
    ("first_error_focal_alpha", 0.3),
    ("confidence_length_alpha", 0.1),
    ("confidence_loss_weighting", "match-draft"),
    ("confidence_detach_features", False),
]


@pytest.mark.parametrize(("name", "value"), _REMOVED_EXPERIMENT_OPTIONS)
def test_removed_experiments_are_rejected_by_both_clis(name, value, capsys):
    flag = "--" + name.replace("_", "-")
    option = [flag] if isinstance(value, bool) else [flag, str(value)]
    for parse in (TrainConfig.resolve, legacy_cli.parse_train_args):
        with pytest.raises(SystemExit) as exc:
            parse(["--verifier-name-or-path", "dummy", *option])
        assert exc.value.code == 2
        assert flag in capsys.readouterr().err


@pytest.mark.parametrize(("name", "value"), _REMOVED_EXPERIMENT_OPTIONS)
def test_removed_experiments_are_rejected_in_yaml(tmp_path, name, value, capsys):
    path = tmp_path / "old-experiment.yaml"
    path.write_text(
        json.dumps(
            {
                "train": {
                    "verifier": {"verifier_name_or_path": "dummy"},
                    "dspark": {name: value},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        TrainConfig.resolve(["--config", str(path)])
    assert exc.value.code == 2
    assert f"unsupported dspark option(s): {name}" in capsys.readouterr().err


@pytest.mark.parametrize("head_type", ["vanilla", "gated", "rnn"])
def test_native_markov_and_confidence_options_remain_supported(tmp_path, head_type):
    args = [
        "--verifier-name-or-path",
        "dummy",
        "--markov-head-type",
        head_type,
        "--markov-rank",
        "128",
        "--confidence-head-alpha",
        "0.5",
        "--no-confidence-head-with-markov",
    ]
    cfg = TrainConfig.resolve(args)
    legacy = legacy_cli.parse_train_args(args)
    for values in (cfg.flatten(), vars(legacy)):
        assert values["markov_head_type"] == head_type
        assert values["markov_rank"] == 128
        assert values["enable_confidence_head"] is True
        assert values["confidence_head_alpha"] == 0.5
        assert values["confidence_head_with_markov"] is False
    path = tmp_path / "native-dspark.yaml"
    path.write_text(cfg.dump_yaml(), encoding="utf-8")
    assert TrainConfig.resolve(["--config", str(path)]).flatten() == cfg.flatten()
