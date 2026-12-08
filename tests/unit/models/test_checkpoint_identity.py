"""Checkpoint names must identify the same model before and after serialization."""

import copy
import json

import pytest

from speculators import SpeculatorModel, SpeculatorModelConfig
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models import DSparkSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

CONFIG_CASES = [
    (DSparkSpeculatorConfig, "dspark", "DSparkDraftModel", "DSparkSpeculator"),
]


def _config(config_class, algorithm, **kwargs):
    return config_class(
        speculators_config=SpeculatorsConfig(
            algorithm=algorithm,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=None, architectures=["Qwen3ForCausalLM"]
            ),
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("config_class", "algorithm", "architecture", "legacy"), CONFIG_CASES
)
def test_config_only_save_identifies_registered_model(
    tmp_path, config_class, algorithm, architecture, legacy
):
    config = _config(config_class, algorithm)
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["architectures"] == [architecture]
    assert (
        saved["speculators_model_type"]
        == saved["speculators_config"]["algorithm"]
        == algorithm
    )
    assert "auto_map" not in saved
    assert not (tmp_path / "config.py").exists()
    restored = SpeculatorModelConfig.from_pretrained(tmp_path)
    assert type(restored) is config_class
    assert (
        SpeculatorModel.registered_model_class_from_config(restored).__name__
        == architecture
    )


@pytest.mark.parametrize(
    ("config_class", "algorithm", "architecture", "legacy"),
    [case for case in CONFIG_CASES if case[3]],
)
def test_old_architecture_names_and_empty_auto_map_resave_cleanly(
    tmp_path, config_class, algorithm, architecture, legacy
):
    old = _config(config_class, algorithm).to_dict()
    old["architectures"] = [legacy]
    old["auto_map"] = {"": f"config.{config_class.__name__}"}
    original = copy.deepcopy(old)
    restored = SpeculatorModelConfig.from_dict(old)
    restored.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["architectures"] == [architecture]
    assert "auto_map" not in saved
    assert saved["speculators_config"] == original["speculators_config"]
    assert old == original
