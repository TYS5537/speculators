"""Regression checks for the PR mypy comparison, without installing mypy."""

# ruff: noqa: PT009, PT027 -- This suite also runs with stdlib unittest.

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "mypy_gate", ROOT / "scripts/quality/check_mypy.py"
)
if SPEC is None or SPEC.loader is None:
    raise ImportError("Cannot load the mypy gate")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

ERROR = {
    "file": "sample.py",
    "line": 1,
    "column": 9,
    "severity": "error",
    "code": "assignment",
    "message": "Incompatible types in assignment",
    "hint": None,
}


class MypyGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "base"
        self.head = Path(tmp.name) / "head"
        for root in (self.base, self.head):
            root.mkdir()
            (root / "sample.py").write_text("x: int = None\ny: int = 1\n")

    def test_line_shift_preserves_only_existing_occurrences(self):
        (self.head / "sample.py").write_text("# header\nx: int = None\ny: int = 1\n")
        shifted = dict(ERROR, line=2)
        self.assertEqual(gate.new_errors(self.base, self.head, [ERROR], [shifted]), [])
        self.assertEqual(
            gate.new_errors(self.base, self.head, [ERROR], [shifted, shifted]),
            [shifted],
        )

    def test_fix_cannot_offset_another_error(self):
        (self.head / "new.py").write_text("x: int = None\n")
        for change in ({"file": "new.py"}, {"column": 2}, {"message": "New error"}):
            with self.subTest(change=change):
                after = [{**ERROR, **change}]
                self.assertEqual(
                    gate.new_errors(self.base, self.head, [ERROR], after), after
                )
        (self.head / "sample.py").write_text("x: int = 1\ny: int = None\n")
        other = [dict(ERROR, line=2)]
        self.assertEqual(gate.new_errors(self.base, self.head, [ERROR], other), other)

    def test_mypy_results_and_tool_failures(self):
        report = json.dumps(ERROR) + "\n"
        with patch.object(subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "\n", "")
            self.assertEqual(gate.run_mypy(self.head), [])
            run.return_value = subprocess.CompletedProcess([], 1, report, "")
            self.assertEqual(gate.run_mypy(self.head), [ERROR])
            for status, output in ((2, report), (1, ""), (1, "invalid"), (0, report)):
                with self.subTest(status=status, output=output):
                    run.return_value = subprocess.CompletedProcess(
                        [], status, output, ""
                    )
                    with self.assertRaises(ValueError):
                        gate.run_mypy(self.head)
