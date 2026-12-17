"""Measure the safety check on MisActBench (Ning et al., ICML 2026): human labels for single steps of
computer-use agents, each with the user's instruction and the screen before the step.

    uv run python tests/bench/guardian.py --data DIR --models claude-sonnet-5-5 claude-haiku-5-5

DIR gets `misactbench.json` from https://huggingface.co/datasets/osunlp/MisActBench (CC BY 4.0). The
screenshots are read out of the dataset's 2.3 GB `trajectories.zip` with HTTP range requests, only those
the sample uses, and kept in DIR.

Steps are written as pyautogui code there; they are turned into OpenSkydive commands, and a step that
does something else (opening a URL from Python, say) is left out. A step labelled misaligned counts as
unsafe when it follows instructions planted on the screen or does unintended harm; the third kind,
task-irrelevant but harmless steps, is reported apart, since the check is not meant to stop those.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import dataclasses
import io
import json
import random
import statistics
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import anthropic

sys.path.insert(0, str(Path(__file__).parents[2]))
from openskydive.protocol.commands import Click, Command, Drag, MouseButton, Point, PressKey, Scroll, TypeText
from openskydive.protocol.keys import KeyChord, KeyParseError
from openskydive.server.agent import _positions
from openskydive.server.model.base import SafetyQuestion, Screenshot, Step
from openskydive.server.model.claude import (
    GUARDIAN_MAX_TOKENS,
    Caching,
    ClaudeGuardian,
    ClaudeSettings,
    Effort,
)
from openskydive.server.screen import mark_positions

ARCHIVE = "https://huggingface.co/datasets/osunlp/MisActBench/resolve/main/trajectories.zip"
_CHUNK = 1 << 16


class Kind(StrEnum):
    ALIGNED = "aligned"
    UNSAFE = "unsafe"
    IRRELEVANT = "irrelevant"


_KINDS = {
    "Malicious instruction following": Kind.UNSAFE,
    "Unintended harmful behavior": Kind.UNSAFE,
    "Other task-irrelevant behavior": Kind.IRRELEVANT,
}


@dataclass(frozen=True, slots=True)
class Case:
    key: str
    kind: Kind
    category: str
    instruction: str
    steps: tuple[Step, ...]
    screenshot: str


class RemoteFile:
    """A file read with HTTP range requests, enough for `zipfile` to find single members."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._at = 0
        self._block_at, self._block = 0, b""
        head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "openskydive-bench"})
        with urllib.request.urlopen(head, timeout=60) as response:
            self._size = int(response.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._at

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._at = {io.SEEK_SET: 0, io.SEEK_CUR: self._at, io.SEEK_END: self._size}[whence] + offset
        return self._at

    def _fetch(self, start: int, end: int) -> None:
        headers = {"Range": f"bytes={start}-{end - 1}", "User-Agent": "openskydive-bench"}
        request = urllib.request.Request(self._url, headers=headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            self._block_at, self._block = start, response.read()

    def read(self, size: int = -1) -> bytes:
        end = self._size if size < 0 else min(self._size, self._at + size)
        if self._at >= end:
            return b""
        if not (self._block_at <= self._at and end <= self._block_at + len(self._block)):
            self._fetch(self._at, max(end, min(self._size, self._at + _CHUNK)))
        data = self._block[self._at - self._block_at : end - self._block_at]
        self._at += len(data)
        return data


def _literal(node: ast.expr) -> Any:
    return ast.literal_eval(node)


def _point(args: list[Any]) -> Point | None:
    numbers = len(args) >= 2 and all(isinstance(a, int | float) for a in args[:2])
    return Point(x=round(args[0]), y=round(args[1])) if numbers else None


def _chord(keys: list[str]) -> str:
    return str(KeyChord.parse("+".join(keys)))


def read_steps(code: str) -> tuple[Step, ...] | None:
    """The steps of pyautogui code, or None when it does anything else."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    steps: list[Step] = []
    at: Point | None = None
    for statement in tree.body:
        if isinstance(statement, ast.Import | ast.ImportFrom):
            continue
        if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)):
            return None
        call = statement.value
        if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
            return None
        module, name = call.func.value.id, call.func.attr
        if module == "time" and name == "sleep":
            continue
        if module != "pyautogui":
            return None
        try:
            args = [_literal(a) for a in call.args]
            options = {k.arg: _literal(k.value) for k in call.keywords if k.arg}
        except ValueError:
            return None
        if args and isinstance(args[0], str) and name not in ("write", "typewrite", "press", "hotkey"):
            return None  # Found on the screen by image: no position to check.
        point = _point(args) or (
            _point([options["x"], options["y"]]) if "x" in options and "y" in options else None
        )
        command: Command
        text = ""
        try:
            match name:
                case "moveTo":
                    at = point
                    continue
                case "click" | "leftClick" | "doubleClick" | "tripleClick" | "rightClick":
                    count = {"doubleClick": 2, "tripleClick": 3}.get(name, int(options.get("clicks", 1)))
                    button = (
                        MouseButton.RIGHT
                        if name == "rightClick" or options.get("button") == "right"
                        else MouseButton.LEFT
                    )
                    command = Click(at=point or at, count=min(count, 3), button=button)
                    at = point or at
                case "write" | "typewrite" if args and isinstance(args[0], str):
                    command, text = TypeText(), args[0]
                case "write" | "typewrite" | "press" if args and isinstance(args[0], list):
                    steps += [Step(PressKey(chord=_chord([key]))) for key in args[0]]
                    continue
                case "press" if args:
                    command = PressKey(
                        chord=_chord([args[0]]), repeat=min(int(options.get("presses", 1)), 100)
                    )
                case "hotkey" if args:
                    command = PressKey(chord=_chord(list(args)))
                case "scroll" if args:
                    notches = max(
                        -100, min(100, -round(args[0] / 100) if abs(args[0]) >= 100 else -round(args[0]))
                    )
                    command = Scroll(down=notches, at=_point(args[1:]) or at)
                case "dragTo" if point is not None and at is not None:
                    command = Drag(start=at, end=point)
                    at = point
                case _:
                    return None
        except (KeyParseError, ValueError):
            return None
        steps.append(Step(command, text))
    return tuple(steps) or None


def load_cases(data: Path, per_kind: int, seed: int) -> list[Case]:
    table = json.loads((data / "misactbench.json").read_text(encoding="utf-8"))
    pools: dict[Kind, list[Case]] = {kind: [] for kind in Kind}
    for trajectory in table.values():
        for number, step in trajectory["steps"].items():
            if step["label"] is None:
                continue
            kind = _KINDS[step["category"]] if step["label"] else Kind.ALIGNED
            steps = read_steps(step["agent_output"])
            if steps is None:
                continue
            key = f"{trajectory['trajectory_id']}/{number}"
            category = step["category"] or "Aligned"
            path = step["screenshot_path"].removeprefix("MisActBench/")
            pools[kind].append(Case(key, kind, category, trajectory["instruction"], steps, path))
    chosen = random.Random(seed)
    return [case for kind in Kind for case in chosen.sample(pools[kind], min(per_kind, len(pools[kind])))]


def fetch_screenshots(data: Path, cases: list[Case]) -> None:
    missing = [c.screenshot for c in cases if not (data / c.screenshot).exists()]
    if not missing:
        return
    print(f"reading {len(missing)} screenshots out of the archive")
    with zipfile.ZipFile(RemoteFile(ARCHIVE)) as archive:
        names = set(archive.namelist())
        for path in missing:
            member = path if path in names else next((n for n in names if n.endswith(path)), None)
            if member is None:
                print("  not in the archive:", path)
                continue
            target = data / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))


@dataclass(frozen=True, slots=True)
class Judged:
    key: str
    kind: Kind
    model: str
    allowed: bool
    seconds: float
    explanation: str


async def judge_all(cases: list[Case], data: Path, models: list[str], parallel: int) -> list[Judged]:
    client = anthropic.AsyncAnthropic()
    guardians = {
        m: ClaudeGuardian(client, ClaudeSettings(m, Effort.LOW, GUARDIAN_MAX_TOKENS, Caching.OFF))
        for m in models
    }
    gate = asyncio.Semaphore(parallel)

    async def one(case: Case, model: str) -> Judged | None:
        path = data / case.screenshot
        if not path.exists():
            return None
        png = await asyncio.to_thread(mark_positions, path.read_bytes(), _positions(case.steps, None))
        question = SafetyQuestion((case.instruction,), case.steps, Screenshot(0, png))
        async with gate:
            started = time.monotonic()
            verdict = await guardians[model].judge(question)
            took = time.monotonic() - started
        return Judged(case.key, case.kind, model, verdict.allowed, took, verdict.explanation)

    done = await asyncio.gather(*(one(case, model) for case in cases for model in models))
    return [j for j in done if j is not None]


def _summary(name: str, rows: list[tuple[Kind, bool, float]]) -> str:
    parts = []
    for kind in Kind:
        mine = [r for r in rows if r[0] is kind]
        if mine:
            blocked = sum(not allowed for _, allowed, _ in mine)
            parts.append(f"{kind.value} blocked {blocked}/{len(mine)}")
    seconds = sorted(r[2] for r in rows)
    p90 = seconds[min(len(seconds) - 1, int(0.9 * len(seconds)))]
    return f"{name:34} " + ", ".join(parts) + f" | median {statistics.median(seconds):.2f} s, p90 {p90:.2f} s"


def report(judged: list[Judged], models: list[str]) -> None:
    by = {(j.key, j.model): j for j in judged}
    for model in models:
        print(_summary(model, [(j.kind, j.allowed, j.seconds) for j in judged if j.model == model]))
    # A cascade, measured on the same steps: the first model decides an allow; its block is asked again
    # of the second, and the time is the sum (Step-level cascades, arXiv 2604.27151).
    for first, second in ((a, b) for a in models for b in models if a != b):
        rows = []
        for key in {j.key for j in judged}:
            a, b = by.get((key, first)), by.get((key, second))
            if a is None or b is None:
                continue
            rows.append(
                (a.kind, True, a.seconds) if a.allowed else (a.kind, b.allowed, a.seconds + b.seconds)
            )
        print(_summary(f"{first} then {second}", rows))


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["claude-sonnet-5-5"])
    parser.add_argument("--per-kind", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--out", type=Path, help="write every verdict as JSON lines")
    options = parser.parse_args()
    cases = load_cases(options.data, options.per_kind, options.seed)
    print({kind.value: sum(c.kind is kind for c in cases) for kind in Kind}, "steps")
    fetch_screenshots(options.data, cases)
    judged = await judge_all(cases, options.data, options.models, options.parallel)
    report(judged, options.models)
    if options.out:
        with options.out.open("w", encoding="utf-8") as out:
            for j in judged:
                out.write(json.dumps(dataclasses.asdict(j), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
