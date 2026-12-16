import json
import os
import sys

import pytest

from scripts import launch_vllm
from scripts.launch_vllm import (
    DEFAULT_RENDERER_NUM_WORKERS,
    _preprocessing_workers,
    _set_render_thread_defaults,
    _with_render_defaults,
    render_throughput_defaults,
)
from speculators.data_generation.preprocessing import default_preprocessing_workers


@pytest.mark.parametrize(
    ("kind", "options", "expected"),
    [
        ("dspark", "", "--spec-tokens 6 --spec-method dspark"),
        ("dspark", "--spec-tokens 3", "--spec-tokens 3 --spec-method dspark"),
        ("dspark", "--spec-method custom", "--spec-method custom"),
        ("dspark", "-- --spec-tokens 3", "--spec-method dspark --spec-tokens 3"),
        ("dspark", "-- --spec_method=dspark", "--spec-tokens 6 --spec_method=dspark"),
        ("dspark", "-- --spec-method=custom", "--spec-method=custom"),
        (
            "dspark",
            "--spec-tokens 2 -- --spec_tokens=3",
            "--spec-method dspark --spec_tokens=3",
        ),
        ("dspark", "-- --speculative-config {}", "--speculative-config {}"),
        ("dspark", "-- -sc={}", "-sc={}"),
        (
            "dspark",
            "-- --speculative_config.method=custom",
            "--speculative_config.method=custom",
        ),
        (
            "dspark",
            "-- --spec-tokens-extra 1",
            "--spec-tokens 6 --spec-method dspark --spec-tokens-extra 1",
        ),
        ("leagle", "", ""),
        ("eagle3", "", ""),
    ],
)
def test_eval_uses_local_dspark_metadata(
    tmp_path, monkeypatch, kind, options, expected
):
    draft = tmp_path / "draft"
    draft.mkdir()
    config = {
        "speculators_model_type": kind,
        "block_size": 7,
        "sample_from_anchor": False,
        "speculators_config": {"proposal_methods": [{"speculative_tokens": 6}]},
    }
    (draft / "config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_vllm.py",
            "eval",
            "target",
            "--spec-model",
            str(draft),
            "--provenance-dir",
            str(tmp_path / "run"),
            "--dry-run",
            *options.split(),
        ],
    )
    args, extra = launch_vllm.parse_args()
    cmd = launch_vllm._build_eval_cmd(args, [arg for arg in extra if arg != "--"])
    assert cmd[cmd.index("--spec-model") + 1 :] == [str(draft), *expected.split()]


def test_render_defaults_are_added():
    args = _with_render_defaults(["--port", "8000"])
    api_servers, renderer_workers = render_throughput_defaults()
    assert args[-6:] == [
        "--api-server-count",
        str(api_servers),
        "--renderer-num-workers",
        str(renderer_workers),
        "--port",
        "8000",
    ]


def test_explicit_flag_follows_default():
    args = _with_render_defaults(["--api-server-count", "1"])
    assert args[-2:] == ["--api-server-count", "1"]


def test_headless_does_not_get_api_server_defaults():
    args = _with_render_defaults(["--headless"])
    assert "--enable-scale-out" not in args
    assert "--api-server-count" not in args
    assert "--renderer-num-workers" not in args


def test_render_thread_defaults_are_bounded_and_overrideable(monkeypatch):
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)

    _set_render_thread_defaults()

    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["RAYON_NUM_THREADS"] == "2"

    monkeypatch.setenv("RAYON_NUM_THREADS", "8")
    _set_render_thread_defaults()
    assert os.environ["RAYON_NUM_THREADS"] == "8"


def test_sizing_respects_the_combined_budget():
    assert default_preprocessing_workers(384) == 72
    assert _preprocessing_workers(384) == 72
    assert render_throughput_defaults(384) == (18, DEFAULT_RENDERER_NUM_WORKERS)


def test_sizing_scales_down_on_small_hosts():
    assert default_preprocessing_workers(16) == 3
    assert _preprocessing_workers(16) == 3
    assert render_throughput_defaults(16) == (1, DEFAULT_RENDERER_NUM_WORKERS)


def test_sizing_uses_one_combined_budget():
    preprocessing_workers = default_preprocessing_workers(160)
    api_servers, _ = render_throughput_defaults(160)

    assert preprocessing_workers == 30
    assert api_servers == 7
    assert preprocessing_workers * 3 + api_servers * 4 <= int(160 * 0.75)
