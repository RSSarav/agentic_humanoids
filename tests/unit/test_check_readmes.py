"""Ticket 114: the documentation gate detects each failure case on a synthetic tree (CPU only)."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("check_readmes", Path(__file__).resolve().parents[2] / "scripts/dev/check_readmes.py")
cr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cr)

GOOD_README = ("# m\n## Purpose\nx\n## Environment\nsonic\n## Public interface\nf\n## Example\n>>> f()\n## Tests\npytest\n"
               "Configuration: configs/m.yaml\n")
GOOD_PY = 'def f():\n    """Do f.\n\n    >>> f()\n    """\n\n\nclass C:\n    """C.\n\n    Example: C()\n    """\n\n    def m(self):\n        """M.\n\n        >>> C().m()\n        """\n'


def _tree(tmp: Path, readme: str = GOOD_README, py: str = GOOD_PY, top: bool = True) -> Path:
    mod = tmp / "src/agentic_humanoids/m"
    mod.mkdir(parents=True)
    (mod / "a.py").write_text(py)
    (mod / "README.md").write_text(readme)
    if top:
        (tmp / "README.md").write_text("[m](src/agentic_humanoids/m/README.md)\n")
    return tmp


def test_complete_module_passes(tmp_path):
    r = cr.audit(_tree(tmp_path))
    assert r["ok"] and r["public_items"] == 3 and not r["without_sample"]


def test_missing_readme_detected(tmp_path):
    t = _tree(tmp_path)
    (t / "src/agentic_humanoids/m/README.md").unlink()
    assert cr.audit(t)["dirs_without_readme"] == ["src/agentic_humanoids/m"]


@pytest.mark.parametrize("drop,section", [("## Tests\npytest\n", "tests"), ("## Example\n>>> f()\n", "example")])
def test_missing_section_detected(tmp_path, drop, section):
    r = cr.audit(_tree(tmp_path, readme=GOOD_README.replace(drop, "")))
    assert section in r["module_readme_missing_sections"]["src/agentic_humanoids/m/README.md"]


def test_undocumented_function_detected(tmp_path):
    r = cr.audit(_tree(tmp_path, py=GOOD_PY + "\n\ndef g():\n    return 1\n"))
    assert any(u.endswith(" g") for u in r["undocumented"]) and not r["ok"]


def test_undocumented_public_method_detected_private_ignored(tmp_path):
    py = GOOD_PY + '\n\nclass D:\n    """D.\n\n    >>> D()\n    """\n\n    def run(self):\n        return 1\n\n\nclass _P:\n    def run(self):\n        return 1\n'
    und = cr.audit(_tree(tmp_path, py=py))["undocumented"]
    assert len(und) == 1 and und[0].endswith(" run")


def test_missing_sample_reported_and_gated_only_on_request(tmp_path):
    t = _tree(tmp_path, py=GOOD_PY + '\n\ndef h():\n    """No sample here."""\n')
    r = cr.audit(t)
    assert r["ok"] and len(r["without_sample"]) == 1
    assert cr.main(["--root", str(t), "--out", "audit.json", "--require-examples"]) == 1


def test_unlinked_module_readme_detected(tmp_path):
    r = cr.audit(_tree(tmp_path, top=False))
    assert r["unlinked_module_readmes"] == ["src/agentic_humanoids/m/README.md"]
