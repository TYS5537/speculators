"""Validate SpecZip extraction options without starting a vLLM worker."""

import json
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers
from hs_connectors.speczip import SpecZipCodec
from safetensors.torch import save_file

from scripts import launch_vllm
from tests.standalone.test_qwen4b_bestarch_scripts import run_shell


@pytest.mark.parametrize("recipe", ["leagle_qwen3_4b_700k", "qwen3_4b_bestarch"])
@pytest.mark.parametrize("mode", ["legacy", "defaults", "device", "overrides"])
def test_qwen_server_speczip_wrapper(recipe, mode):
    """Exercise the actual Bash argument arrays with no network or model launch."""
    root = Path(__file__).resolve().parents[3]
    script = (root / "examples/train" / recipe / "server.sh").read_text()
    setup, launch = script.split("\nenv ASCEND_RT_VISIBLE_DEVICES=", 1)
    command = launch.split(" &\nVLLM_PID=", 1)[0]
    prelude = """
unset SPECZIP_CODEC SPECZIP_DEVICE SPECZIP_QUEUE_DEPTH SPECZIP_WORKERS
unset RESUME DRAFT_MODEL
OUTPUT_DIR="test run"
curl() { return 1; }
"""
    if mode != "legacy":
        prelude += 'SPECZIP_CODEC="test codebook.safetensors"\ntouch "$SPECZIP_CODEC"\n'
    if mode == "overrides":
        prelude += "SPECZIP_DEVICE=npu:2 SPECZIP_QUEUE_DEPTH=8 SPECZIP_WORKERS=3\n"
    elif mode == "device":
        prelude += "SPECZIP_DEVICE=npu:2\n"
    result = run_shell(
        prelude + setup + "\nprintf '%s\\0' ASCEND_RT_VISIBLE_DEVICES=" + command
    )
    assert result.returncode == 0, result.stderr
    args = result.stdout.rstrip("\0").split("\0")
    flags = args[: args.index("--")]
    engine = args[args.index("--") + 1 :]
    assert "--provenance-dir" in flags
    assert flags[flags.index("--target-layer-ids") + 1 :][:5] == [
        "1",
        "9",
        "17",
        "25",
        "33",
    ]
    leagle = recipe.startswith("leagle")
    if mode == "legacy":
        assert not any(arg.startswith("--speczip-") for arg in args)
        if leagle:
            assert flags[flags.index("--hidden-states-backend") + 1] == "file"
        else:
            assert "--hidden-states-backend" not in flags
            assert "--dtype" not in engine
        return
    assert flags.count("--include-last-layer") == 1
    assert engine[engine.index("--dtype") + 1] == "bfloat16"
    path = PurePosixPath(flags[flags.index("--hidden-states-path") + 1])
    assert path.is_absolute()
    assert path.parts[-2:] == ("test run" if leagle else recipe, "hidden_states")
    for flag, expected in {
        "--hidden-states-backend": "speczip",
        "--speczip-codec": "test codebook.safetensors",
        "--speczip-device": "npu:2" if mode in {"overrides", "device"} else None,
        "--speczip-queue-depth": "8" if mode == "overrides" else None,
        "--speczip-workers": "3" if mode == "overrides" else None,
    }.items():
        if expected is None:
            assert flag not in args
            continue
        assert flags.count(flag) == 1
        assert flags[flags.index(flag) + 1] == expected


@pytest.fixture
def launch(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(num_hidden_layers=28, hidden_size=8)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda *_a, **_k: SimpleNamespace(text_config=config)),
    )

    def build(*options, backend="speczip"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "launch_vllm.py",
                "train",
                "target",
                "--provenance-dir",
                str(tmp_path / "provenance"),
                "--dry-run",
                "--hidden-states-backend",
                backend,
                "--hidden-states-path",
                str(tmp_path / "staging"),
                *options,
            ],
        )
        args, vllm_args = launch_vllm.parse_args()
        if "--" in vllm_args:
            vllm_args.remove("--")
        with patch.object(SpecZipCodec, "load", side_effect=AssertionError):
            cmd = launch_vllm._build_train_cmd(args, vllm_args)
        return json.loads(cmd[cmd.index("--kv_transfer_config") + 1])

    return build


@pytest.fixture
def codebook(tmp_path):
    data = torch.randn(48, 4, 8, dtype=torch.bfloat16)
    codec = SpecZipCodec.fit(lambda: [data], ratio=8)
    path = tmp_path / "speczip.safetensors"
    codec.save(path)
    return path


def test_bf16_producer_is_unchanged_without_codebook(launch):
    assert launch() == launch(backend="file")


def test_packed_producer_defaults_and_absolute_codec_path(launch, tmp_path, codebook):
    assert launch("--speczip-codec", codebook.name) == {
        "kv_connector": "SpecZipHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_module_path": "hs_connectors.speczip_hidden_states_connector",
        "kv_connector_extra_config": {
            "shared_storage_path": str(tmp_path / "staging"),
            "speczip_codec": str(codebook.resolve()),
            "speczip_device": "auto",
            "speczip_queue_depth": 4,
            "num_writer_threads": 1,
            "use_synchronization_lock": True,
        },
    }


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "npu", "cuda:12", "npu:0"])
def test_packed_producer_explicit_options(launch, codebook, device):
    cfg = launch(
        "--target-layer-ids",
        "1",
        "9",
        "17",
        "--speczip-codec",
        str(codebook),
        "--speczip-device",
        device,
        "--speczip-workers",
        "2",
        "--speczip-queue-depth",
        "6",
        "--",
        "--dtype",
        "bfloat16",
    )["kv_connector_extra_config"]
    assert cfg["speczip_device"] == device
    assert cfg["speczip_queue_depth"] == 6
    assert cfg["num_writer_threads"] == 2


@pytest.mark.parametrize(
    "option",
    [
        ("--speczip-codec", "codec"),
        ("--speczip-device", "auto"),
        ("--speczip-workers", "1"),
        ("--speczip-queue-depth", "4"),
    ],
)
def test_producer_flags_cannot_be_ignored(launch, option):
    with pytest.raises(SystemExit):
        launch(*option, backend="file")
    with pytest.raises(SystemExit):
        launch("--", *option)
    if option[0] != "--speczip-codec":
        with pytest.raises(ValueError, match="require --speczip-codec"):
            launch(*option)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (["--speczip-device", "cuda:-1"], "speczip-device"),
        (["--speczip-device", "xpu"], "speczip-device"),
        (["--speczip-workers", "0"], "positive"),
        (["--speczip-queue-depth", "-1"], "positive"),
        (["--target-layer-ids", "1", "9"], "layout"),
        (["--", "--dtype=float16"], "BF16"),
    ],
)
def test_reject_incompatible_producer(launch, codebook, options, error):
    with pytest.raises(ValueError, match=error):
        launch("--speczip-codec", str(codebook), *options)


def test_no_missing_or_incompatible_codebook(launch, tmp_path):
    path = tmp_path / "wrong.safetensors"
    with pytest.raises(FileNotFoundError, match="speczip-codec"):
        launch("--speczip-codec", str(path))
    save_file({"unrelated": torch.zeros(2)}, path)
    with pytest.raises(ValueError, match="Invalid SpecZip"):
        launch("--speczip-codec", str(path))
    save_file({"layout": torch.tensor([4, 32])}, path)
    with pytest.raises(ValueError, match="hidden size 8"):
        launch("--speczip-codec", str(path))
