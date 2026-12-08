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
