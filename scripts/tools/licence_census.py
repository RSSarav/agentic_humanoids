#!/usr/bin/env python3
"""Licence census of the running Python environment (installed distribution metadata), grouped for triage.

Run it with each environment's interpreter; it only reads ``importlib.metadata`` and never imports the packages.
The grouping regexes are in ``configs/licence_census.yaml``; the results feed ``docs/release_review.md`` §8.

Usage (from the repository root; needs PyYAML in the environment)::

    .envs/sonic/bin/python scripts/tools/licence_census.py --json logs/licence_census_sonic.json

Prints one count line per group, the members of the listed groups as ``name version: licence``, and a final line
``LICENCE_CENSUS: env=<sys.prefix name> dists=<N> <group>=<n> ...``. Exit code is always 0 (triage, not a gate).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from importlib import metadata
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "configs/licence_census.yaml"


def licence_text(dist: metadata.Distribution, field_chars: int, file_chars: int) -> str:
    """The licence string used for grouping: expression, License field, classifiers, else the LICENSE file start.

    >>> "MIT" in licence_text(metadata.distribution("PyYAML"), 400, 400)
    True
    """
    md = dist.metadata
    parts = [md.get("License-Expression") or "", (md.get("License") or "")[:field_chars]]
    parts += [c.split("::", 1)[1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    text = " | ".join(p.strip() for p in parts if p and p.strip() and p.strip().upper() != "UNKNOWN")
    if text:
        return text
    for f in dist.files or []:
        if re.match(r"(?i)(licen[cs]e|copying)", Path(str(f)).name):
            try:
                return " ".join(Path(dist.locate_file(f)).read_text(errors="replace")[:file_chars].split())
            except OSError:
                continue
    return ""


def classify(text: str, groups: dict[str, str]) -> str:
    """First group whose regex matches ``text`` (case-insensitive); ``unknown`` for an empty text.

    >>> g = {"gpl": r"(?<![LA])GPL", "lgpl": "LGPL", "mit": r"\\bMIT\\b", "other": "."}
    >>> [classify(t, g) for t in ("MIT", "LGPL-3.0", "BSD-3-Clause OR GPL-3.0", "Weird", "")]
    ['mit', 'lgpl', 'gpl', 'other', 'unknown']
    """
    if not text:
        return "unknown"
    for name, rx in groups.items():
        if re.search(rx, text, re.IGNORECASE):
            return name
    return "unknown"


def census(cfg: dict) -> list[dict]:
    """One row per installed distribution (deduplicated by normalised name): name, version, licence, group.

    >>> rows = census(yaml.safe_load((REPO / DEFAULT_CONFIG).read_text()))
    >>> len(rows) > 0 and set(rows[0]) == {"name", "version", "licence", "group"}
    True
    """
    groups = dict(cfg["groups"])
    seen: dict[str, dict] = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name") or ""
        key = re.sub(r"[-_.]+", "-", name).lower()
        if not key or key in seen:
            continue
        text = licence_text(dist, int(cfg["license_field_chars"]), int(cfg["license_file_chars"]))
        seen[key] = {"name": name, "version": dist.version, "licence": text, "group": classify(text, groups)}
    return sorted(seen.values(), key=lambda r: r["name"].lower())


def report(rows: list[dict], cfg: dict, env: str) -> list[str]:
    """Report lines: counts per group, members of the listed groups, and the final ``LICENCE_CENSUS`` line.

    >>> report([{"name": "a", "version": "1", "licence": "GPL", "group": "gpl"}],
    ...        {"groups": {"gpl": "GPL"}, "list_groups": ["gpl"]}, "e")[-1]
    'LICENCE_CENSUS: env=e dists=1 gpl=1 unknown=0'
    """
    names = [*cfg["groups"], "unknown"]
    counts = {g: sum(1 for r in rows if r["group"] == g) for g in names}
    lines = [f"env {env}: {len(rows)} distributions"]
    for g in names:
        lines.append(f"group {g:20s} {counts[g]}")
        if g in cfg.get("list_groups", []):
            lines += [f"    {r['name']} {r['version']}: {r['licence'][:120]}" for r in rows if r["group"] == g]
    lines.append(f"LICENCE_CENSUS: env={env} dists={len(rows)} " + " ".join(f"{g}={counts[g]}" for g in names))
    return lines


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; always returns 0.

    >>> main(["--help"])  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="repo-relative YAML with the licence groups")
    ap.add_argument("--json", default=None, help="also write every row as JSON to this path")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((REPO / args.config).read_text())
    rows = census(cfg)
    env = Path(sys.prefix).name
    print("\n".join(report(rows, cfg, env)))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"env": env, "python": sys.version.split()[0], "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
