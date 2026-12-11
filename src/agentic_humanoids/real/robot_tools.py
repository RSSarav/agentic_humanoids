"""Init's robot-tools check: the scripts in ``$AH_ROBOT_DIR/ah_tools`` must accept every command this checkout sends.

Why: ``ah_tools`` on the robot is one folder shared by every branch that runs ``g1_task.sh setup`` or copies a script
by hand. On 2026-12-11 a ``sonic_planner.py`` copied from a press-point branch had no ``release`` command; the task
loop runs ``sonic_planner.py release`` before every streamed motion, so every DreamControl motion failed and the
executor soft-stopped SONIC (the robot went into damping). Exact file equality would be too strict (other branches add
options, which is fine), so this checks capabilities: each tool's ``--help`` on the robot must name every command /
option in ``real.bringup.tool_requirements``.

* :func:`check` (read-only; Init's ``robot_tools`` checklist item): one robot command reads every tool's ``--help``
  and sha256. A tool that is missing, fails ``--help`` or lacks a required word fails the check, and ``ui_run.py``'s
  Init stops before anything moves. Tools that accept everything but differ from this checkout are only reported.
* :func:`install` (Init, after its own approval card): copy this checkout's version of the failing tools to the robot,
  keeping the robot's copy as ``<tool>.bak-<stamp>``, and verify the sha256.

Example:
    >>> out = ("@@AH_TOOL sonic_planner.py 0\\nusage: sonic_planner.py {start,walk,idle,stop} ...\\n"
    ...        "@@AH_SHA sonic_planner.py abc\\n")
    >>> got = parse_output(out)
    >>> got["sonic_planner.py"]["rc"], got["sonic_planner.py"]["sha256"]
    (0, 'abc')
    >>> missing_words(got["sonic_planner.py"]["help"], ["start", "release", "--port"])
    ['release', '--port']
"""

from __future__ import annotations

import base64
import hashlib
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["REPO", "TOOL_SOURCES", "ToolsReport", "check_command", "parse_output", "missing_words", "check", "install"]

#: repo root (this file is src/agentic_humanoids/real/robot_tools.py)
REPO = Path(__file__).resolve().parents[3]

#: robot tool name -> its source in this checkout (``g1_task.sh setup`` copies the same files to ``ah_tools``)
TOOL_SOURCES = {
    "sonic_planner.py": "scripts/real/robot/sonic_planner.py",
    "stream_motion.py": "scripts/real/robot/stream_motion.py",
    "lowstate_stream.py": "scripts/real/robot/lowstate_stream.py",
    "gripper.py": "src/agentic_humanoids/real/gripper.py",
    "hand_skill.py": "scripts/real/robot/hand_skill.py",
    "inspire_hand.py": "scripts/real/robot/inspire_hand.py",
    "hand_run.py": "scripts/real/robot/hand_run.py",
}

_TOOL_RE = re.compile(r"^@@AH_TOOL (\S+) (-?\d+)$")
_SHA_RE = re.compile(r"^@@AH_SHA (\S+) (\S*)$")


@dataclass
class ToolsReport:
    """Result of :func:`check`: ``bad`` = tool -> what is wrong (missing words, or why ``--help`` failed); ``differ`` =
    tools that pass but are not this checkout's file; ``ok`` = no ``bad``."""

    bad: dict[str, str] = field(default_factory=dict)
    differ: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.bad

    def summary(self, tools_dir: str) -> str:
        """One line for the checklist card.

        Example:
            >>> ToolsReport(bad={"sonic_planner.py": "lacks release"}, checked=["sonic_planner.py"]).summary("/r/ah_tools")
            '/r/ah_tools/sonic_planner.py lacks release: the task loop would fail and soft-stop SONIC; Init offers to install this checkout\\'s copy'
            >>> ToolsReport(differ=["gripper.py"], checked=["gripper.py", "hand_run.py"]).summary("/r")
            'all 2 robot tools accept this code\\'s commands (differ from this checkout, still compatible: gripper.py)'
        """
        if self.bad:
            return ("; ".join(f"{tools_dir}/{t} {why}" for t, why in self.bad.items())
                    + ": the task loop would fail and soft-stop SONIC; Init offers to install this checkout's copy")  # fmt: skip
        extra = f" (differ from this checkout, still compatible: {', '.join(self.differ)})" if self.differ else ""
        return f"all {len(self.checked)} robot tools accept this code's commands{extra}"


def check_command(tools_dir: str, names: list[str], timeout_s: float = 20.0) -> str:
    """One robot command: for each tool, ``--help`` (system ``python3``) between markers, then its sha256.

    Example:
        >>> print(check_command("/r/ah_tools", ["gripper.py"]))
        cd /r/ah_tools && for f in gripper.py; do o=$(timeout 20 python3 "$f" --help 2>&1); echo "@@AH_TOOL $f $?"; printf '%s\\n' "$o"; echo "@@AH_SHA $f $(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)"; done
    """
    files = " ".join(shlex.quote(n) for n in names)
    return (f"cd {shlex.quote(tools_dir)} && for f in {files}; do o=$(timeout {timeout_s:g} python3 \"$f\" --help 2>&1); "
            f"echo \"@@AH_TOOL $f $?\"; printf '%s\\n' \"$o\"; echo \"@@AH_SHA $f $(sha256sum \"$f\" 2>/dev/null | cut -d' ' -f1)\"; done")


def parse_output(stdout: str) -> dict[str, dict[str, Any]]:
    """``{tool: {"rc", "help", "sha256"}}`` from :func:`check_command`'s output (example: module docstring)."""
    out: dict[str, dict[str, Any]] = {}
    cur: str | None = None
    for ln in stdout.splitlines():
        m = _TOOL_RE.match(ln)
        if m:
            cur = m.group(1)
            out[cur] = {"rc": int(m.group(2)), "help": "", "sha256": ""}
            continue
        m = _SHA_RE.match(ln)
        if m and m.group(1) in out:
            out[m.group(1)]["sha256"] = m.group(2)
            cur = None
            continue
        if cur is not None:
            out[cur]["help"] += ln + "\n"
    return out


def missing_words(help_text: str, words: list[str]) -> list[str]:
    """The ``words`` (sub-commands such as ``release``, options such as ``--port``) that ``help_text`` does not name as
    a whole word (``release`` is not found inside ``released``).

    Example:
        >>> missing_words("{start,walk,release} --port PORT released", ["release", "hold", "--port", "--log"])
        ['hold', '--log']
    """
    return [w for w in words if not re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", help_text)]


def local_sha256(name: str, repo: Path = REPO) -> str | None:
    """sha256 of this checkout's copy of tool ``name`` (None when the file is not here).

    Example:
        >>> len(local_sha256("sonic_planner.py") or ""), local_sha256("nope.py")
        (64, None)
    """
    p = repo / TOOL_SOURCES.get(name, "-")
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def judge(parsed: dict[str, dict[str, Any]], requirements: dict[str, list[str]], repo: Path = REPO) -> ToolsReport:
    """:class:`ToolsReport` from :func:`parse_output`'s result.

    Example:
        >>> p = {"sonic_planner.py": {"rc": 0, "help": "{start,walk,idle,stop}", "sha256": "x"},
        ...      "gripper.py": {"rc": 2, "help": "python3: can't open file 'gripper.py'", "sha256": ""}}
        >>> r = judge(p, {"sonic_planner.py": ["start", "release"], "gripper.py": ["open"], "hand_run.py": []})
        >>> r.ok, r.bad
        (False, {'sonic_planner.py': 'lacks release', 'gripper.py': "is missing (python3: can't open file 'gripper.py')", 'hand_run.py': 'was not read'})
    """
    rep = ToolsReport(checked=list(requirements))
    for name, words in requirements.items():
        got = parsed.get(name)
        if got is None:
            rep.bad[name] = "was not read"
            continue
        first = (got["help"].strip().splitlines() or [""])[-1][:120]
        if not got["sha256"]:
            rep.bad[name] = f"is missing ({first})"
            continue
        if got["rc"] != 0:
            rep.bad[name] = f"fails --help (exit {got['rc']}: {first})"
            continue
        miss = missing_words(got["help"], words)
        if miss:
            rep.bad[name] = "lacks " + ", ".join(miss)
            continue
        if got["sha256"] != local_sha256(name, repo):
            rep.differ.append(name)
    return rep


async def check(link: Any, tools_dir: str, requirements: dict[str, list[str]], *, timeout: float = 60.0,
                step: str = "robot_tools", repo: Path = REPO) -> ToolsReport:  # fmt: skip
    """Read every required tool's ``--help`` and sha256 on the robot (read-only) and judge them.

    Example: ``tests/unit/test_robot_tools.py`` (fake robot).
    """
    from agentic_humanoids.real.robot_init import StepFailed

    r = await link.run(check_command(tools_dir, list(requirements)), step=step, timeout=timeout)
    if not r.ok and "@@AH_TOOL" not in r.stdout:
        raise StepFailed.of(f"cannot read the robot tools in {tools_dir}", r)
    return judge(parse_output(r.stdout), requirements, repo)


async def install(link: Any, tools_dir: str, names: list[str], *, timeout: float = 60.0, chunk: int = 60000,
                  step: str = "robot_tools", repo: Path = REPO, stamp: str | None = None) -> list[str]:  # fmt: skip
    """Copy this checkout's version of each tool in ``names`` to ``tools_dir`` on the robot (the robot's copy, if any,
    is kept as ``<tool>.bak-<stamp>``), verified by sha256. Returns one line per tool; raises ``StepFailed``.

    Example: ``tests/unit/test_robot_tools.py`` (fake robot).
    """
    from agentic_humanoids.real.robot_init import StepFailed

    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    lines = []
    for name in names:
        src = repo / TOOL_SOURCES[name]
        data = src.read_bytes()
        want = hashlib.sha256(data).hexdigest()
        dst = f"{tools_dir.rstrip('/')}/{name}"
        q, tmp, bak = shlex.quote(dst), shlex.quote(dst + ".b64"), shlex.quote(f"{dst}.bak-{stamp}")
        r = await link.run(f"mkdir -p {shlex.quote(tools_dir)} && rm -f {tmp} && (test ! -f {q} || cp -p {q} {bak})",
                           step=step, timeout=timeout)  # fmt: skip
        if not r.ok:
            raise StepFailed.of(f"cannot back up {dst}", r)
        b64 = base64.b64encode(data).decode()
        for i in range(0, len(b64), chunk):
            r = await link.run(f"printf %s {b64[i:i + chunk]} >> {tmp}", step=step, timeout=timeout)
            if not r.ok:
                raise StepFailed.of(f"copy of {name} failed", r)
        r = await link.run(f"base64 -d {tmp} > {q}.new && mv {q}.new {q} && rm -f {tmp} && sha256sum {q}", step=step, timeout=timeout)
        got = (r.stdout.split() or [""])[0]
        if not r.ok or got != want:
            raise StepFailed.of(f"{dst} does not verify after the copy (sha256 {got[:12]} != {want[:12]})", r)
        lines.append(f"{dst} <- {TOOL_SOURCES[name]} (sha256 {want[:12]}; robot's old copy kept as {name}.bak-{stamp})")
    return lines
