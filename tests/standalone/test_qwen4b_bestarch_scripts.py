"""Exercise the DSpark launch command without training or network access."""

# ruff: noqa: PT009, S603 -- stdlib unittest with inert Bash command capture.

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "examples/train/qwen3_4b_bestarch"
BASH = (
    shutil.which("bash")
    if os.name != "nt"
    else str(
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Git/bin/bash.exe"
    )
)
if BASH and not Path(BASH).is_file():
    BASH = None
TRAINERS = ("train_dspark.sh",)
LAUNCH_MARKER = "# ============ Launch ============"


def training_arguments(
    name="train_dspark.sh", *, loss_chunk_size=None, draft_model=None
):
    if not BASH:
        raise unittest.SkipTest("Bash required")
    source = (RECIPES / name).read_text(encoding="utf-8")
    config, launch = source.split(LAUNCH_MARKER, 1)
    # The preview runs the real assignments/command, with a known script location.
    config = re.sub(
        r"^REPO_ROOT=.*$",
        "REPO_ROOT=" + shlex.quote(ROOT.as_posix()),
        config,
        flags=re.MULTILINE,
    )
    command = re.search(
        r"^nohup (env .*?) \\\n    >", launch, re.MULTILINE | re.DOTALL
    ).group(1)
    capture = "\ncapture() { printf '%s\\0' \"$@\"; }\ncapture " + command
    env = dict(os.environ)
    env.pop("LOSS_CHUNK_SIZE", None)
    env.pop("DRAFT_MODEL", None)
    if draft_model is not None:
        env["DRAFT_MODEL"] = str(draft_model)
    if loss_chunk_size is not None:
        env["LOSS_CHUNK_SIZE"] = str(loss_chunk_size)
    result = subprocess.run(
        [BASH, "--noprofile", "--norc"],
        env=env,
        input=config + capture,
        capture_output=True,
        text=True,
        check=True,
    )
    args = result.stdout.rstrip("\0").split("\0")
    return args[args.index("-m") + 2 :]


@unittest.skipUnless(BASH, "Bash required")
class DSparkLauncherTests(unittest.TestCase):
    def test_training_command_keeps_bs15_budget(self):
        args = training_arguments()
        expected = {
            "--speculator-type": "dspark",
            "--block-size": "15",
            "--max-anchors": "512",
            "--epochs": "5",
            "--lr": "6e-4",
            "--optimizer": "adamw",
            "--loss-chunk-size": "0",
            "--hidden-states-dtype": "bfloat16",
            "--from-pretrained": (
                "/mnt/s00969542/Dspark_next/speculators/output/"
                "dspark_qwen3_4b_perfectblend_ascend_dspark_wholevocab/checkpoints/4"
            ),
            "--save-path": "./output/qwen3_4b_dspark_bs15_2stage/checkpoints",
            "--log-dir": "./output/qwen3_4b_dspark_bs15_2stage/tensorboard",
            "--run-name": "dspark_bs15_2stage",
        }
        for option, value in expected.items():
            self.assertEqual(args[args.index(option) + 1], value)
        self.assertIn("--no-resume-from-checkpoint", args)
        self.assertNotIn("--activation-checkpointing", args)

    def test_pretrained_command_keeps_bs15_and_inherits_checkpoint_architecture(self):
        args = training_arguments(draft_model="/models/dspark bs7")
        self.assertEqual(
            args[args.index("--from-pretrained") + 1], "/models/dspark bs7"
        )
        self.assertEqual(args[args.index("--block-size") + 1], "15")
        self.assertIn("--no-resume-from-checkpoint", args)
        for option in (
            "--num-layers",
            "--full-attention-indices",
            "--target-layer-ids",
            "--markov-rank",
            "--markov-head-type",
            "--enable-confidence-head",
            "--confidence-head-with-markov",
        ):
            self.assertNotIn(option, args)

    def test_chunk_budget_override_keeps_decoder_checkpointing_off(self):
        for value in (0, 64, 129):
            with self.subTest(value=value):
                args = training_arguments(loss_chunk_size=value)
                self.assertEqual(args[args.index("--loss-chunk-size") + 1], str(value))
                self.assertNotIn("--activation-checkpointing", args)

    def test_launchers_resolve_checkout_and_override_stale_pythonpath(self):
        for name in (*TRAINERS, "server.sh"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                checkout = Path(temporary) / "checkout"
                scripts = checkout / "examples/train/qwen3_4b_bestarch"
                scripts.mkdir(parents=True)
                script = scripts / name
                source = (
                    (RECIPES / name)
                    .read_text(encoding="utf-8")
                    .split(LAUNCH_MARKER, 1)[0]
                )
                script.write_text(
                    source + '\nprintf "%s\\n" "$PWD" "$PYTHONPATH"\n', encoding="utf-8"
                )
                env = dict(os.environ, PYTHONPATH="/old/checkout/src")
                result = subprocess.run(
                    [BASH, str(script)],
                    cwd=temporary,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                cwd, paths = result.stdout.strip().splitlines()[-2:]
                self.assertTrue(cwd.endswith("/checkout"))
                self.assertEqual(paths, cwd + "/src:" + cwd + "/hs_connectors/src")

    def test_server_records_provenance(self):
        source = (RECIPES / "server.sh").read_text(encoding="utf-8")
        self.assertIn('--provenance-dir "$SERVER_PROVENANCE_DIR"', source)
        self.assertIn(
            'SERVER_PROVENANCE_DIR="./output/qwen3_4b_dspark_bs15_2stage/server/',
            source,
        )


if __name__ == "__main__":
    unittest.main()
