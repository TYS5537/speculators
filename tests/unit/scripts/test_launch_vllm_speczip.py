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


def run_offline_recipe(settings="", filename="generate.sh"):
    """Run both Bash scripts in a temporary directory with mocked vLLM and CLI."""
    root = Path(__file__).resolve().parents[3]
    script = root / "examples/train/hs_compression" / filename
    return run_shell(
        r"""
unset VLLM_NPUS VLLM_PORT CONCURRENCY MAX_SAMPLES SPECZIP_CODEC SPECZIP_CACHE
unset SPECZIP_RATIO TEACHER_COMPRESSION TEACHER_THRESHOLD RESUME DRAFT_MODEL MODEL
unset SOURCE_DATASET RESAMPLED_DIR MAX_TOKENS
export DATA_PATH="prepared data" PYTHON=mock_python
mkdir "$DATA_PATH"
export BASH_ENV="$PWD/stubs"
cat > "$BASH_ENV" <<'SH'
env() { echo "server $*"; echo "imports ${PYTHONPATH:-}"; }
curl() {
    # Only report readiness after the mock launch has been captured.
    [[ -n "${VLLM_PID:-}" ]] || return 1
    wait "$VLLM_PID"
}
kill() { echo "stopped $*"; }
mock_python() {
    echo "python $*"
    echo "imports ${PYTHONPATH:-}"
    if [[ "$1" == scripts/speczip.py ]]; then
        mkdir -p "$SPECZIP_CACHE"
        touch "$SPECZIP_CACHE/speczip.safetensors"
    else
        return "${CLIENT_RC:-0}"
    fi
}
SH
"""
        + settings
        + f'\nbash "{script.as_posix()}"\n'
    )


@pytest.mark.parametrize("packed", [False, True])
def test_resample_recipe_uses_dedicated_sync_scheduler(packed):
    settings = "export MAX_SAMPLES=9 SOURCE_DATASET=source.jsonl"
    if packed:
        settings += "\nexport SPECZIP_CODEC=codec.safetensors\ntouch codec.safetensors"
    result = run_offline_recipe(settings, filename="resample_and_generate.sh")
    assert result.returncode == 0, result.stderr
    (server,) = (s for s in result.stdout.splitlines() if s.startswith("server "))
    (client,) = (s for s in result.stdout.splitlines() if s.startswith("python "))
    assert (
        "--scheduler-cls hs_connectors.final_token_scheduler.FinalTokenScheduler"
        in server
    )
    assert "--no-async-scheduling --no-enable-prefix-caching" in server
    assert "--data-parallel-size 8" in server
    assert "--provenance-dir" in server
    assert "--provenance-dir" in client
    assert "--target-layer-ids 1 9 17 25 33" in client
    assert "scripts/resample_and_generate.py" in client
    assert "--dataset source.jsonl" in client
    assert "--max-samples 9" in client
    assert "--output-dir ./resampled_hs/qwen3_4b_700k" in client
    if packed:
        assert "--speczip-codec codec.safetensors" in server
        assert "--speczip-codec codec.safetensors" in client
    else:
        assert "--hidden-states-backend file" in server
        assert "--speczip-codec" not in client


@pytest.mark.parametrize("status", [0, 7])
def test_resample_recipe_checks_existing_run_without_launching(status):
    result = run_offline_recipe(
        f"""
export RESAMPLED_DIR="finished data" CLIENT_RC={status}
mkdir "$RESAMPLED_DIR"
touch "$RESAMPLED_DIR/ready.json"
""",
        filename="resample_and_generate.sh",
    )
    assert result.returncode == status
    assert "--check-ready" in result.stdout
    assert "scripts/launch_vllm.py" not in result.stdout
    assert "stopped " not in result.stdout


def test_offline_recipe_calibrates_then_generates_on_eight_npus():
    root = Path(__file__).resolve().parents[3]
    result = run_offline_recipe(
        "export PYTHONPATH=old-install\n"
        f'(cd "{root.as_posix()}" && echo "checkout $PWD")'
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    checkout = next(
        line.removeprefix("checkout ") for line in lines if line.startswith("checkout ")
    )
    # Both servers, both generation clients, and the codec fit use this checkout.
    imports = [line for line in lines if line.startswith("imports ")]
    path = f"{checkout}/src:{checkout}/hs_connectors/src:{checkout}:old-install"
    assert imports == [f"imports {path}"] * 5
    raw, packed = [line for line in lines if line.startswith("server ")]
    first, fit, full = [line for line in lines if line.startswith("python ")]
    stops = [i for i, line in enumerate(lines) if line.startswith("stopped ")]
    assert len(stops) == 2
    assert lines.index(first) < stops[0] < lines.index(fit) < lines.index(packed)
    assert lines.index(full) < stops[1]
    for server in (raw, packed):
        assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 " in server
        assert "--data-parallel-size 8" in server
        assert "--provenance-dir " in server
    for client in (first, full):
        assert "--endpoint http://127.0.0.1:8003/v1" in client
        assert "--concurrency 128 --validate-outputs --fail-on-error" in client
    assert "--speczip-codec" not in raw + first
    assert "--max-samples 256" in first
    assert "scripts/speczip.py --fit-only" in fit
    assert "--ratio 16 --teacher-compression bf16" in fit
    assert "--max-samples" not in full
    for command in (packed, full):
        assert "/zipped_hs/qwen3_4b_700k/speczip.safetensors" in command


def test_offline_recipe_resumes_with_overrides_and_stops_on_error():
    result = run_offline_recipe("""
export VLLM_NPUS=2,5 VLLM_PORT=8080 CONCURRENCY=16 MAX_SAMPLES=40 CLIENT_RC=7
export SPECZIP_CACHE="cached data"
mkdir "$SPECZIP_CACHE"
touch "$SPECZIP_CACHE/speczip.safetensors"
""")
    assert result.returncode == 7, result.stderr
    assert "scripts/speczip.py" not in result.stdout
    assert "ASCEND_RT_VISIBLE_DEVICES=2,5 " in result.stdout
    assert "--data-parallel-size 2" in result.stdout
    assert "--endpoint http://127.0.0.1:8080/v1" in result.stdout
    assert "--concurrency 16 " in result.stdout
    assert "--max-samples 40 --output cached data" in result.stdout
    assert result.stdout.count("--speczip-codec cached data/speczip.safetensors") == 2
    assert result.stdout.count("stopped ") == 1


def test_offline_recipe_does_not_refit_an_explicit_missing_codec():
    result = run_offline_recipe("export SPECZIP_CODEC=missing.safetensors")
    assert result.returncode == 2
    assert "Missing SpecZip codebook" in result.stderr
    assert "scripts/speczip.py" not in result.stdout
    assert "scripts/launch_vllm.py" not in result.stdout


def test_offline_recipe_forwards_adaptive_topk_settings():
    result = run_offline_recipe(
        'export MODEL="local model" TEACHER_COMPRESSION=topk TEACHER_THRESHOLD=0.997'
    )
    assert result.returncode == 0, result.stderr
    assert "--teacher-compression topk --teacher-model local model" in result.stdout
    assert "--teacher-threshold 0.997" in result.stdout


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
unset RESUME DRAFT_MODEL VLLM_NPUS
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
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1" in flags
    assert engine[engine.index("--data-parallel-size") + 1] == "2"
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
    config = SimpleNamespace(num_hidden_layers=28, hidden_size=8, vocab_size=128)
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


def test_topk_producer_uses_matching_local_model(launch, tmp_path):
    data = torch.randn(48, 4, 8, dtype=torch.bfloat16)
    codebook = tmp_path / "speczip.safetensors"
    for vocab in (128, 64):
        SpecZipCodec.fit(
            lambda: [data],
            ratio=8,
            teacher_compression="topk",
            teacher_vocab_size=vocab,
        ).save(codebook)
        if vocab == 128:
            with pytest.raises(ValueError, match="local target"):
                launch("--speczip-codec", codebook.name)
            (tmp_path / "target").mkdir()
            extra = launch("--speczip-codec", codebook.name)[
                "kv_connector_extra_config"
            ]
            assert extra["speczip_teacher_model"] == str(
                (tmp_path / "target").resolve()
            )
        else:
            with pytest.raises(ValueError, match="vocabulary"):
                launch("--speczip-codec", codebook.name)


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
