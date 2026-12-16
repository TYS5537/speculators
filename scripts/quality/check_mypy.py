"""Compare full mypy reports for the PR merge and its target commit."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from difflib import SequenceMatcher
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_mypy(root: Path) -> list[dict]:
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--check-untyped-defs", "--output=json"],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode not in (0, 1):
        raise ValueError(
            f"mypy failed in {root} ({result.returncode}): {result.stdout}"
        )
    errors = []
    for line in result.stdout.strip().splitlines():
        item = json.loads(line)
        if not isinstance(item, dict) or item.get("severity") not in ("error", "note"):
            raise ValueError(f"Unexpected mypy diagnostic: {line}")
        if item["severity"] == "error":
            errors.append(item)
    if result.returncode != int(bool(errors)):
        raise ValueError(f"mypy exit status and diagnostics disagree in {root}")
    return errors


def new_errors(
    base: Path, head: Path, before: list[dict], after: list[dict]
) -> list[dict]:
    """Match repeated diagnostics one-to-one, allowing unchanged lines to shift."""

    @cache
    def old_lines(filename: str) -> dict[int, int]:
        original = base / filename
        if not original.is_file():
            return {}
        left = original.read_bytes().splitlines()
        right = (head / filename).read_bytes().splitlines()
        if left == right:
            return {n: n for n in range(1, len(left) + 1)}
        matcher = SequenceMatcher(None, left, right, autojunk=False)
        return {
            j + offset: i + offset
            for i, j, size in matcher.get_matching_blocks()
            for offset in range(1, size + 1)
        }

    def key(item: dict, line: int) -> tuple:
        return item["file"], line, item["column"], item["code"], item["message"]

    remaining = Counter(key(item, item["line"]) for item in before)
    added = []
    for item in after:
        old_line = old_lines(item["file"]).get(item["line"], -1)
        signature = key(item, old_line)
        if old_line > 0 and remaining[signature]:
            remaining[signature] -= 1
        else:
            added.append(item)
    return added


def report(errors: list[dict]) -> None:
    for item in errors:
        print(
            f"{item['file']}:{item['line']}:{item['column'] + 1}: "
            f"error: {item['message']}  [{item['code']}]"
        )
        if item.get("hint"):
            print(item["hint"])


def main(base: Path) -> int:
    if not (base / "pyproject.toml").is_file() or base.resolve() == ROOT:
        raise ValueError("Expected a separate checkout of the PR base")
    before = run_mypy(base)
    after = run_mypy(ROOT)
    print("::group::Full mypy report for the proposed merge")
    report(after)
    print("::endgroup::")
    added = new_errors(base, ROOT, before, after)
    print(f"mypy: {len(before)} base, {len(after)} merge, {len(added)} new errors")
    report(added)
    return int(bool(added))


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
