"""Tests for scripts/tools/licence_census.py (P4-licence dependency census). CPU only, seconds."""

from __future__ import annotations

import doctest
import importlib.util
import json
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "tools" / "licence_census.py"
CFG = yaml.safe_load((REPO / "configs" / "licence_census.yaml").read_text())


def _load():
    spec = importlib.util.spec_from_file_location("licence_census", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load()


def test_config_groups_compile_and_order():
    for rx in CFG["groups"].values():
        re.compile(rx)
    g = CFG["groups"]
    cases = {
        "MIT": "mit", "Apache-2.0": "apache", "BSD-3-Clause": "bsd_isc_psf", "MPL-2.0 AND MIT": "mpl",
        "GNU Lesser General Public License v3 (LGPLv3)": "lgpl", "LGPL-2.1": "lgpl",
        "BSD | GNU General Public License v3 (GPLv3)": "gpl", "GPLv2+": "gpl",
        "NVIDIA Proprietary Software": "nvidia_proprietary", "AGPL-3.0": "agpl",
        "Free for non-commercial use": "non_commercial", "Something odd": "other", "": "unknown",
    }
    for text, group in cases.items():
        assert lc.classify(text, g) == group, text
    assert set(CFG["list_groups"]) <= {*g, "unknown"}


def test_main_writes_json(tmp_path: Path, capsys):
    out = tmp_path / "c.json"
    assert lc.main(["--json", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["rows"] and all(r["group"] in {*CFG["groups"], "unknown"} for r in data["rows"])
    assert re.search(rf"LICENCE_CENSUS: env=\S+ dists={len(data['rows'])} ", capsys.readouterr().out)


def test_doctests():
    res = doctest.testmod(lc, optionflags=doctest.ELLIPSIS)
    assert res.failed == 0 and res.attempted > 0
