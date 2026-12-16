"""Capture the real eval script's argv without starting an evaluator or model."""

# ruff: noqa: PT009 -- The standalone suite runs with unittest, without pytest.

import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash") or "C:/Program Files/Git/bin/bash.exe"


def script_command(**overrides):
    env = {
        **os.environ,
        "CANDIDATE_HEAD": "auto",
        "CANDIDATE_RERANK": "auto",
        "CANDIDATE_SVD_RANK": "",
        "CANDIDATE_TOP_K": "",
        "LEAGLE_BLOCK_SIZE": "",
        **overrides,
    }
    return subprocess.run(  # noqa: S603 -- exec is replaced with an argv printer.
        [
            BASH,
            "-c",
            'exec() { printf "\\0ARGV\\0"; printf "%s\\0" "$@"; }; '
            'script_path="$1"; shift; source "$script_path"',
            "_",
            (ROOT / "examples/evaluate/leagle_qwen3_4b_700k.sh").as_posix(),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@unittest.skipUnless(Path(BASH).is_file(), "bash unavailable")
class LeagleEvalScriptTests(unittest.TestCase):
    def test_numeric_options_reach_eval_arguments(self):
        cases = (("", "", ""), ("256", "128", "3"), ("192", "64", "1"))
        for rank, top_k, block_size in cases:
            with self.subTest(rank=rank, top_k=top_k, block_size=block_size):
                result = script_command(
                    CANDIDATE_SVD_RANK=rank,
                    CANDIDATE_TOP_K=top_k,
                    LEAGLE_BLOCK_SIZE=block_size,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("\0ARGV\0", result.stdout)
                args = result.stdout.split("\0ARGV\0")[1].rstrip("\0").split("\0")
                for flag, expected in (
                    ("--candidate-svd-rank", rank),
                    ("--candidate-top-k", top_k),
                    ("--leagle-block-size", block_size),
                ):
                    if expected:
                        self.assertIn(flag, args)
                        self.assertEqual(args[args.index(flag) + 1], expected)
                    else:
                        self.assertNotIn(flag, args)

    def test_invalid_script_options_fail_without_launching(self):
        for settings in (
            {"CANDIDATE_SVD_RANK": "0"},
            {"CANDIDATE_SVD_RANK": "abc"},
            {"CANDIDATE_TOP_K": "-1"},
            {"CANDIDATE_SVD_RANK": "256", "CANDIDATE_HEAD": "0"},
            {"LEAGLE_BLOCK_SIZE": "0"},
            {"LEAGLE_BLOCK_SIZE": "2.5"},
        ):
            with self.subTest(**settings):
                result = script_command(**settings)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("\0ARGV\0", result.stdout)
