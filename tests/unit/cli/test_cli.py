"""Smoke tests for the speculators CLI."""

import sys
from importlib import import_module
from unittest.mock import AsyncMock, Mock

import click
import pytest
from typer.testing import CliRunner

from speculators.cli import app

# Rich uses COLUMNS when rendering help, so keep assertions independent of the
# terminal width provided by the environment running the tests.
runner = CliRunner(env={"COLUMNS": "200"})


def unstyled_output(result):
    """Return CLI output without terminal styling for stable assertions."""
    return click.unstyle(result.output)


class TestRootApp:
    def test_no_args_shows_help(self):
        result = runner.invoke(app, [])
        assert "Usage" in unstyled_output(result)

    def test_help(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "Pipeline" in unstyled_output(result)

    def test_version(self):
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "speculators version:" in unstyled_output(result)

    def test_pipeline_commands_in_help(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        assert "prepare-data" in output
        assert "generate-offline-data" in output
        assert "regenerate-responses" in output
        assert "train" in output


class TestPrepareDataCommand:
    def test_help(self):
        result = runner.invoke(app, ["prepare-data", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        assert "--model" in output
        assert "--data" in output
        assert "--output" in output
        assert "--seq-length" in output

    def test_missing_required_args(self):
        result = runner.invoke(app, ["prepare-data"])
        assert result.exit_code != 0

    def test_allow_empty_output_in_help(self):
        result = runner.invoke(app, ["prepare-data", "--help"])
        assert result.exit_code == 0
        assert "--allow-empty-output" in unstyled_output(result)

    def test_overwrite_in_help(self):
        result = runner.invoke(app, ["prepare-data", "--help"])
        assert result.exit_code == 0
        assert "--overwrite" in unstyled_output(result)

    def test_render_endpoint_in_help(self):
        result = runner.invoke(app, ["prepare-data", "--help"])
        assert result.exit_code == 0
        assert "--render-endpoint" in unstyled_output(result)


class TestGenerateOfflineDataCommand:
    def test_help(self):
        result = runner.invoke(app, ["generate-offline-data", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        assert "--endpoint" in output
        assert "--preprocessed-data" in output
        assert "--speczip-codec" in output
        assert "--concurrency" in output
        assert "--world-size" in output
        assert "--rank" in output

    def test_speczip_codec_reaches_both_entrypoints(self, monkeypatch):
        typed = import_module("speculators.cli.generate_offline_data")
        legacy = import_module("scripts.data_generation_offline")
        run = AsyncMock()
        monkeypatch.setattr(typed, "load_from_disk", Mock(return_value=[]))
        monkeypatch.setattr(typed, "setup_root_logger", Mock())
        monkeypatch.setattr(typed._offline_runner, "run_generation", run)
        option = ["--speczip-codec", "calibration/codebook.safetensors"]
        result = runner.invoke(app, ["generate-offline-data", *option])
        assert result.exit_code == 0, result.output
        assert run.await_args.args[0].speczip_codec == option[1]
        monkeypatch.setattr(sys, "argv", ["data_generation_offline.py", *option])
        assert legacy.parse_args().speczip_codec == option[1]

    def test_fail_on_error_in_help(self):
        result = runner.invoke(app, ["generate-offline-data", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        assert "--fail-on-error" in output
        assert "--max-retries" in output
        assert "--validate-outputs" in output

    @pytest.mark.parametrize(
        "options",
        [
            ["--rank", "5", "--world-size", "2"],
            ["--concurrency", "0"],
            ["--concurrency", "-1"],
        ],
    )
    def test_offline_scripts_reject_invalid_options_before_loading(
        self, monkeypatch, options
    ):
        typed = import_module("speculators.cli.generate_offline_data")
        legacy = import_module("scripts.data_generation_offline")
        load = Mock(side_effect=AssertionError("must reject before loading"))
        monkeypatch.setattr(typed, "load_from_disk", load)
        monkeypatch.setattr(legacy, "load_from_disk", load)
        result = runner.invoke(app, ["generate-offline-data", *options])
        assert result.exit_code == 2
        assert options[0] in result.output
        monkeypatch.setattr(sys, "argv", ["data_generation_offline.py", *options])
        with pytest.raises(SystemExit) as exc:
            legacy.main()
        assert exc.value.code == 2
        load.assert_not_called()


class TestRegenerateResponsesCommand:
    def test_help(self):
        result = runner.invoke(app, ["regenerate-responses", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        assert "--endpoint" in output
        assert "--dataset" in output
        assert "--concurrency" in output
        assert "--max-tokens" in output

    def test_invalid_max_retries(self):
        result = runner.invoke(app, ["regenerate-responses", "--max-retries", "-1"])
        assert result.exit_code != 0

    def test_invalid_sampling_params(self):
        result = runner.invoke(
            app, ["regenerate-responses", "--sampling-params", "not-json"]
        )
        assert result.exit_code != 0

    def test_sampling_params_must_be_object(self):
        result = runner.invoke(
            app, ["regenerate-responses", "--sampling-params", "[1,2,3]"]
        )
        assert result.exit_code != 0

    def test_split_only_applies_to_presets(self, tmp_path):
        dataset = tmp_path / "prompts.jsonl"
        dataset.touch()
        result = runner.invoke(
            app,
            [
                "regenerate-responses",
                "--dataset",
                str(dataset),
                "--split",
                "custom",
            ],
        )
        assert result.exit_code != 0
        assert "only apply to dataset presets" in unstyled_output(result)

    def test_invalid_temperature(self):
        result = runner.invoke(
            app, ["regenerate-responses", "--temperature", "not json"]
        )
        assert result.exit_code != 0

    def test_reasoning_effort_weights_must_sum_to_one(self):
        dist = '{"low": 0.2, "high": 0.3}'
        result = runner.invoke(
            app, ["regenerate-responses", "--reasoning-effort", dist]
        )
        assert result.exit_code != 0
        assert "must sum to 1.0" in unstyled_output(result)

    def test_temperature_weights_must_sum_to_one(self):
        result = runner.invoke(
            app, ["regenerate-responses", "--temperature", '{"0.6": 0.8, "0.8": 0.8}']
        )
        assert result.exit_code != 0
        assert "must sum to 1.0" in unstyled_output(result)


class TestTrainCommand:
    def test_help(self):
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0
        output = unstyled_output(result)
        assert "--verifier-name-or-path" in output
        assert "--config" in output
        assert "--speculator-type" in output

    def test_train_appears_in_pipeline_panel(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "train" in unstyled_output(result)
