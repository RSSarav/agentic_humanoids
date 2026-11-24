#!/usr/bin/env python3
"""Write or check ``configs/versions.yaml``: env versions, upstream pins, checkpoint hashes (issue 002).

The manifest records, read from what is installed on the host (nothing is downloaded or installed):

* ``envs``: per env (``trajgen``, ``sonic``, ``dreamcontrol``) the Python version, key package versions,
  git-pinned installs (url + commit), editable installs (repo-relative path); the full ``name==version``
  freeze goes to ``env_freeze`` at the end of the file.
* ``upstream``: each clone under ``submodules/`` with its pin (``scripts/remote/clifford/submodules.pins``)
  and the commit actually checked out.
* ``files``: checkpoints and model files with size and SHA-256. Files of 2 GiB or more are listed by
  size only (``sha256: null``, ``hashed: false``).
* ``hf_models``: the learned-perception models in ``${HF_HOME}`` (default ``~/.cache/hf``) with the
  snapshot revision and every snapshot file (size + SHA-256).
* ``remote_revisions`` and ``host``: informational (never fail a check).

Paths are written relative to the repo root, ``~`` (home) or ``${HF_HOME}``; never host-absolute.

Usage (from the repo root; any Python >= 3.10 with PyYAML, e.g. ``python3`` or ``.envs/sonic/bin/python``)::

    python3 scripts/tools/versions_manifest.py --write                 # (re)generate configs/versions.yaml
    python3 scripts/tools/versions_manifest.py --check                 # exit 0 = matches, 1 = mismatch
    python3 scripts/tools/versions_manifest.py --check --fast          # sizes only (no hashing), seconds
    python3 scripts/tools/versions_manifest.py --check --sections files hf_models --fast

Example output of ``--check --fast`` (last lines)::

    OK    files/sonic_last  size 469418283
    OK    hf_models/google/owlv2-base-patch16-ensemble  revision cfd3195ba4ea (8 files)
    VERSIONS_CHECK: PASS (0 mismatches, 61 checked, fast)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SCHEMA = "ah-versions/1"
HASH_LIMIT_BYTES = 2 * 1024**3  # files >= 2 GiB are listed by size only
DEFAULT_MANIFEST = "configs/versions.yaml"
PINS_FILE = "scripts/remote/clifford/submodules.pins"
SECTIONS = ("envs", "upstream", "files", "hf_models", "env_freeze")

#: Key packages recorded per env (only the ones installed at --write time are written).
ENV_PACKAGES: dict[str, list[str]] = {
    "trajgen": [
        "torch", "torchvision", "jax", "jaxlib", "jax-cuda12-plugin", "jaxlie", "jaxls", "pyroki",
        "pytorch_kinematics", "numpy", "scipy", "clip-anytorch", "smplx", "spacy", "pydantic", "pyyaml",
        "viser", "yourdfpy", "trimesh", "setuptools", "pytest", "isaac_utils", "agentic_humanoids",
    ],
    "sonic": [
        "torch", "torchvision", "numpy", "scipy", "isaacsim", "isaacsim-kernel", "isaaclab", "gear_sonic",
        "rsl-rl-lib", "warp-lang", "mujoco", "transformers", "huggingface_hub", "safetensors", "onnx",
        "opencv-python", "smplx", "smpl_sim", "vector_quantize_pytorch", "pydantic", "pyyaml", "fastapi",
        "uvicorn", "httpx", "imageio", "trimesh", "pytest", "agentic_humanoids",
    ],
    "dreamcontrol": ["torch", "isaacsim", "isaaclab", "numpy", "agentic_humanoids"],
}

#: Checkpoints / model files outside the HF cache: (name, path spec, kind, where it comes from).
FILES: list[tuple[str, str, str, str]] = [
    ("sonic_last", "submodules/GR00T-WholeBodyControl/sonic_release/last.pt", "checkpoint",
     "HF nvidia/GEAR-SONIC via download_from_hf.py --training --no-smpl (scripts/env/install_sonic_env.sh)"),
    ("sonic_step_041550", "submodules/GR00T-WholeBodyControl/sonic_release/model_step_041550.pt", "checkpoint",
     "HF nvidia/GEAR-SONIC (same download)"),
    ("sonic_config", "submodules/GR00T-WholeBodyControl/sonic_release/config.yaml", "config",
     "HF nvidia/GEAR-SONIC (same download)"),
    ("omnicontrol_humanml3d", "assets/dreamcontrol/omnicontrol_ckpt/model_humanml3d.pt", "checkpoint",
     "Google Drive id in DreamControl TrajGen README (scripts/dreamcontrol/stage_trajgen_workspace.sh)"),
    ("glove_data", "assets/dreamcontrol/glove/our_vab_data.npy", "embedding", "GloVe subset (same script)"),
    ("glove_idx", "assets/dreamcontrol/glove/our_vab_idx.pkl", "embedding", "GloVe subset (same script)"),
    ("glove_words", "assets/dreamcontrol/glove/our_vab_words.pkl", "embedding", "GloVe subset (same script)"),
    ("clip_vit_b32", "~/.cache/clip/ViT-B-32.pt", "checkpoint",
     "OpenAI CLIP, fetched by clip-anytorch on first OmniControl load"),
    ("ik_workspace_right", "assets/workspace/g1_29_right_rubber_hand_waist-fixed.npz", "derived",
     "project-generated arm workspace map (motiongen/ik)"),
    ("ik_workspace_left", "assets/workspace/g1_29_left_rubber_hand_waist-fixed.npz", "derived",
     "project-generated arm workspace map (motiongen/ik)"),
]

#: Learned-perception models (user decision: HF_HOME=$HOME/.cache/hf, used offline).
HF_MODELS: list[str] = [
    "google/owlv2-base-patch16-ensemble",
    "IDEA-Research/grounding-dino-tiny",
    "facebook/sam2.1-hiera-small",
    "depth-anything/Depth-Anything-V2-Small-hf",
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
]

#: Informational pins that cannot be re-derived locally (never checked).
REMOTE_REVISIONS: dict[str, dict[str, str]] = {
    "nvidia/GEAR-SONIC": {
        "revision": "6733128a3d8a523b1418b06bca3cdf61c8b0987f",
        "source": "internal/Investigations/Incompatibilty_test/evidence/sonic_model.md",
    },
}

_ENV_QUERY = r"""
import importlib.metadata as md, json, sys
want = json.loads(sys.argv[1])
out = {"python": sys.version.split()[0], "packages": {}, "vcs": {}, "editable": {}, "freeze": []}
seen = set()
for d in md.distributions():
    name = d.metadata["Name"]
    if name is None or name.lower() in seen:
        continue
    seen.add(name.lower())
    out["freeze"].append(f"{name}=={d.version}")
    try:
        du = json.loads(d.read_text("direct_url.json") or "null")
    except Exception:
        du = None
    if du:
        if du.get("vcs_info"):
            out["vcs"][name] = {"url": du.get("url"), "commit": du["vcs_info"].get("commit_id")}
        elif (du.get("dir_info") or {}).get("editable"):
            out["editable"][name] = du.get("url", "").removeprefix("file://")
for w in want:
    try:
        out["packages"][w] = md.version(w)
    except md.PackageNotFoundError:
        pass
out["freeze"].sort(key=str.lower)
print(json.dumps(out))
"""


@dataclass
class Ctx:
    """Where things live on this host (all paths absolute).

    Example:
        >>> c = Ctx(root=Path("/r"), home=Path("/h"), hf_home=Path("/h/.cache/hf"))
        >>> c.hash_limit == HASH_LIMIT_BYTES
        True
    """

    root: Path
    home: Path
    hf_home: Path
    hash_limit: int = HASH_LIMIT_BYTES

    @classmethod
    def from_env(cls, root: Path) -> Ctx:
        """Build from the process environment (``HOME``; ``HF_HOME`` default ``~/.cache/hf``).

        Example:
            >>> Ctx.from_env(Path(".")).hf_home.name in ("hf", os.environ.get("HF_HOME", "hf").rstrip("/").split("/")[-1])
            True
        """
        home = Path.home()
        hf = Path(os.environ.get("HF_HOME") or home / ".cache" / "hf")
        return cls(root=root.resolve(), home=home.resolve(), hf_home=hf.resolve())


@dataclass
class Finding:
    """One check line: status is OK, MISMATCH, MISSING or INFO (INFO never fails).

    Example:
        >>> str(Finding("files/x", "OK", "size 3"))
        'OK    files/x  size 3'
    """

    key: str
    status: str
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.status:<5} {self.key}  {self.detail}".rstrip()


@dataclass
class Report:
    """All findings of a check; ``failed`` counts MISMATCH + MISSING.

    Example:
        >>> r = Report([Finding("a", "OK"), Finding("b", "MISMATCH", "x"), Finding("c", "INFO")])
        >>> (r.failed, r.checked)
        (1, 2)
    """

    findings: list[Finding] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return sum(f.status in ("MISMATCH", "MISSING") for f in self.findings)

    @property
    def checked(self) -> int:
        return sum(f.status != "INFO" for f in self.findings)


# ----------------------------------------------------------------------------------------- paths
def contract_path(p: Path, ctx: Ctx) -> str:
    """Write an absolute path relative to the repo root, ``${HF_HOME}`` or ``~`` (in that order).

    Example:
        >>> c = Ctx(root=Path("/h/proj"), home=Path("/h"), hf_home=Path("/h/.cache/hf"))
        >>> [contract_path(Path(p), c) for p in ("/h/proj/a/b.pt", "/h/.cache/hf/hub/x", "/h/.cache/clip/c.pt", "/opt/z")]
        ['a/b.pt', '${HF_HOME}/hub/x', '~/.cache/clip/c.pt', '/opt/z']
    """
    p = Path(p)
    for base, prefix in ((ctx.root, ""), (ctx.hf_home, "${HF_HOME}/"), (ctx.home, "~/")):
        try:
            rel = p.relative_to(base)
        except ValueError:
            continue
        return (prefix + rel.as_posix()) if prefix else (rel.as_posix() or ".")
    return p.as_posix()


def expand_path(spec: str, ctx: Ctx) -> Path:
    """Inverse of :func:`contract_path`.

    Example:
        >>> c = Ctx(root=Path("/h/proj"), home=Path("/h"), hf_home=Path("/h/.cache/hf"))
        >>> [expand_path(s, c).as_posix() for s in ("a/b.pt", "${HF_HOME}/hub/x", "~/.cache/clip/c.pt", "/opt/z")]
        ['/h/proj/a/b.pt', '/h/.cache/hf/hub/x', '/h/.cache/clip/c.pt', '/opt/z']
    """
    if spec.startswith("${HF_HOME}"):
        return ctx.hf_home / spec[len("${HF_HOME}"):].lstrip("/")
    if spec == "~" or spec.startswith("~/"):
        return ctx.home / spec[2:]
    p = Path(spec)
    return p if p.is_absolute() else ctx.root / p


# ---------------------------------------------------------------------------------------- hashing
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Streamed SHA-256 of a file (never loads it whole).

    Example:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "a.txt"; _ = p.write_bytes(b"abc")
        >>> sha256_file(p)
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_entry(path: Path, ctx: Ctx, **extra: str) -> dict:
    """Manifest entry for one file: path spec, size, SHA-256 (``None`` when >= ``ctx.hash_limit``).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); _ = (d / "w.bin").write_bytes(b"abc")
        >>> e = file_entry(d / "w.bin", Ctx(root=d, home=d.parent, hf_home=d / "hf"), name="w")
        >>> (e["name"], e["path"], e["size"], e["sha256"][:8], e["hashed"])
        ('w', 'w.bin', 3, 'ba7816bf', True)
        >>> file_entry(d / "w.bin", Ctx(root=d, home=d.parent, hf_home=d / "hf", hash_limit=2))["sha256"] is None
        True
    """
    size = path.stat().st_size
    hashed = size < ctx.hash_limit
    return {**extra, "path": contract_path(path, ctx), "size": size,
            "sha256": sha256_file(path) if hashed else None, "hashed": hashed}


# ---------------------------------------------------------------------------------------- sources
def parse_pins(text: str) -> dict[str, dict[str, str]]:
    """Parse ``submodules.pins`` lines ``<name> <url> <sha>`` (``#`` comments ignored).

    Example:
        >>> parse_pins("# c\\nDreamControl https://g/DC.git ec28b508\\n")
        {'DreamControl': {'url': 'https://g/DC.git', 'pin': 'ec28b508'}}
    """
    pins = {}
    for line in text.splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) == 3:
            pins[parts[0]] = {"url": parts[1], "pin": parts[2]}
    return pins


def git_head(path: Path) -> str | None:
    """Commit checked out in a git clone, or ``None`` (not a clone / git missing).

    Example:
        >>> import tempfile
        >>> git_head(Path(tempfile.mkdtemp())) is None
        True
    """
    try:
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) == 40 and (path / ".git").exists() else None


def query_env(python: Path, packages: Iterable[str]) -> dict | None:
    """Ask an env's interpreter for its versions (metadata only; imports nothing heavy, no GPU).

    Returns ``None`` when the interpreter is missing. Output keys: python, packages, vcs, editable, freeze.

    Example:
        >>> q = query_env(Path(sys.executable), ["pyyaml"])
        >>> sorted(q) == ['editable', 'freeze', 'packages', 'python', 'vcs'] and q["python"] == sys.version.split()[0]
        True
    """
    if not python.exists():
        return None
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([str(python), "-I", "-c", _ENV_QUERY, json.dumps(list(packages))],
                       capture_output=True, text=True, timeout=300, env=env, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"env query failed for {python}: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def hf_snapshot(repo_id: str, ctx: Ctx) -> tuple[str | None, Path | None]:
    """Revision (``refs/main``) and snapshot dir of a model in ``${HF_HOME}/hub``; ``(None, None)`` if absent.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); m = d / "hub" / "models--org--m"
        >>> (m / "refs").mkdir(parents=True); _ = (m / "refs" / "main").write_text("abc123\\n")
        >>> (m / "snapshots" / "abc123").mkdir(parents=True)
        >>> rev, snap = hf_snapshot("org/m", Ctx(root=d, home=d, hf_home=d)); (rev, snap.name)
        ('abc123', 'abc123')
    """
    base = ctx.hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))
    ref = base / "refs" / "main"
    if not ref.is_file():
        return None, None
    rev = ref.read_text().strip()
    snap = base / "snapshots" / rev
    return rev, (snap if snap.is_dir() else None)


# --------------------------------------------------------------------------------------- building
def build_manifest(ctx: Ctx, *, envs: dict[str, list[str]] | None = None,
                   files: list[tuple[str, str, str, str]] | None = None, hf_models: list[str] | None = None,
                   env_query: Callable[[Path, Iterable[str]], dict | None] = query_env,
                   head_of: Callable[[Path], str | None] = git_head) -> dict:
    """Read the host and return the manifest dict (see module docstring for the layout).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); _ = (d / "w.pt").write_bytes(b"abc")
        >>> m = build_manifest(Ctx(root=d, home=d.parent, hf_home=d / "hf"), envs={}, files=[("w", "w.pt", "checkpoint", "test")],
        ...                    hf_models=[], env_query=lambda p, k: None, head_of=lambda p: None)
        >>> (m["schema"], m["files"][0]["size"], m["files"][0]["sha256"][:8], m["upstream"])
        ('ah-versions/1', 3, 'ba7816bf', {})
    """
    envs = ENV_PACKAGES if envs is None else envs
    files = FILES if files is None else files
    hf_models = HF_MODELS if hf_models is None else hf_models
    out: dict = {"schema": SCHEMA, "generator": "scripts/tools/versions_manifest.py --write",
                 "hash_limit_bytes": ctx.hash_limit, "envs": {}, "upstream": {}, "files": [], "hf_models": {},
                 "remote_revisions": REMOTE_REVISIONS, "host": host_info(), "env_freeze": {}}
    for name, pkgs in envs.items():
        exe = ctx.root / ".envs" / name / "bin" / "python"
        q = env_query(exe, pkgs)
        entry: dict = {"python_exe": contract_path(exe, ctx), "present": q is not None}
        if q is not None:
            entry.update(python=q["python"], packages=q["packages"], vcs=q["vcs"],
                         editable={k: contract_path(Path(v), ctx) for k, v in q["editable"].items()})
            out["env_freeze"][name] = q["freeze"]
        out["envs"][name] = entry
    pins_path = ctx.root / PINS_FILE
    pins = parse_pins(pins_path.read_text()) if pins_path.is_file() else {}
    for name, pin in pins.items():
        path = ctx.root / "submodules" / name
        out["upstream"][name] = {"path": contract_path(path, ctx), **pin, "head": head_of(path)}
    for name, spec, kind, source in files:
        p = expand_path(spec, ctx)
        if p.is_file():
            out["files"].append(file_entry(p, ctx, name=name, kind=kind, source=source))
        else:
            out["files"].append({"name": name, "kind": kind, "source": source, "path": spec, "size": None,
                                 "sha256": None, "hashed": False, "missing": True})
    for repo_id in hf_models:
        rev, snap = hf_snapshot(repo_id, ctx)
        entry = {"revision": rev, "files": []}
        if snap is not None:
            for f in sorted(snap.rglob("*")):
                if f.is_file():
                    entry["files"].append(file_entry(f, ctx))
        out["hf_models"][repo_id] = entry
    return out


def host_info() -> dict:
    """Informational host facts: NVIDIA driver and uv version (``None`` when unavailable).

    Example:
        >>> sorted(host_info())
        ['nvidia_driver', 'uv']
    """
    def first_line(cmd: list[str]) -> str | None:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None

    uv = os.environ.get("UV") or str(Path.home() / ".local" / "bin" / "uv")
    return {"nvidia_driver": first_line(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            "uv": first_line([uv, "--version"])}


def dump_manifest(m: dict) -> str:
    """YAML text with a short header (keys keep their order).

    Example:
        >>> dump_manifest({"schema": "ah-versions/1"}).splitlines()[-1]
        'schema: ah-versions/1'
    """
    header = ("# Version & checkpoint manifest (issue 002). GENERATED: do not edit by hand.\n"
              "# Regenerate: python3 scripts/tools/versions_manifest.py --write\n"
              "# Check:      python3 scripts/tools/versions_manifest.py --check [--fast]\n"
              "# Paths are relative to the repo root, ~ (home) or ${HF_HOME} (default ~/.cache/hf).\n"
              "# sha256 is null (hashed: false) for files >= hash_limit_bytes (2 GiB): listed by size only.\n")
    return header + yaml.safe_dump(m, sort_keys=False, width=120, default_flow_style=False)


# --------------------------------------------------------------------------------------- checking
def _check_file(prefix: str, rec: dict, ctx: Ctx, fast: bool) -> Finding:
    if rec.get("missing"):
        return Finding(prefix, "INFO", f"recorded as missing ({rec['path']})")
    p = expand_path(rec["path"], ctx)
    if not p.is_file():
        return Finding(prefix, "MISSING", rec["path"])
    size = p.stat().st_size
    if size != rec["size"]:
        return Finding(prefix, "MISMATCH", f"size {size} != {rec['size']} ({rec['path']})")
    if fast or not rec.get("hashed"):
        return Finding(prefix, "OK", f"size {size}" + ("" if rec.get("hashed") else " (>= limit, not hashed)"))
    got = sha256_file(p)
    if got != rec["sha256"]:
        return Finding(prefix, "MISMATCH", f"sha256 {got[:12]} != {rec['sha256'][:12]} ({rec['path']})")
    return Finding(prefix, "OK", f"sha256 {got[:12]}")


def _diff_freeze(want: list[str], got: list[str], limit: int = 6) -> str:
    """Short text listing package differences between two freezes ('' when equal).

    Example:
        >>> _diff_freeze(["a==1", "b==2"], ["a==1", "b==3", "c==1"])
        'changed b 2->3; added c==1'
    """
    w = dict(x.split("==", 1) for x in want)
    g = dict(x.split("==", 1) for x in got)
    parts = [f"changed {k} {w[k]}->{g[k]}" for k in sorted(w.keys() & g.keys()) if w[k] != g[k]]
    parts += [f"removed {k}=={w[k]}" for k in sorted(w.keys() - g.keys())]
    parts += [f"added {k}=={g[k]}" for k in sorted(g.keys() - w.keys())]
    more = f"; ... {len(parts) - limit} more" if len(parts) > limit else ""
    return "; ".join(parts[:limit]) + more


def check_manifest(m: dict, ctx: Ctx, *, fast: bool = False, sections: Iterable[str] = SECTIONS,
                   env_query: Callable[[Path, Iterable[str]], dict | None] = query_env,
                   head_of: Callable[[Path], str | None] = git_head) -> Report:
    """Compare a manifest with the host; returns every finding (see :class:`Report`).

    Example (a deliberately wrong hash is detected):
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); _ = (d / "w.pt").write_bytes(b"abc"); c = Ctx(root=d, home=d.parent, hf_home=d / "hf")
        >>> m = build_manifest(c, envs={}, files=[("w", "w.pt", "checkpoint", "t")], hf_models=[],
        ...                    env_query=lambda p, k: None, head_of=lambda p: None)
        >>> check_manifest(m, c, sections=["files"]).failed
        0
        >>> m["files"][0]["sha256"] = "0" * 64
        >>> [str(f)[:45] for f in check_manifest(m, c, sections=["files"]).findings]
        ['MISMATCH files/w  sha256 ba7816bf8f01 != 0000']
    """
    sections = set(sections)
    rep = Report()
    if m.get("schema") != SCHEMA:
        rep.findings.append(Finding("schema", "MISMATCH", f"{m.get('schema')} != {SCHEMA}"))
        return rep
    if "envs" in sections or "env_freeze" in sections:
        for name, rec in m.get("envs", {}).items():
            key = f"envs/{name}"
            q = env_query(expand_path(rec["python_exe"], ctx), list(rec.get("packages", {})))
            if not rec.get("present"):
                rep.findings.append(Finding(key, "INFO", "recorded as not built" + (" (now present)" if q else "")))
                continue
            if q is None:
                rep.findings.append(Finding(key, "MISSING", rec["python_exe"]))
                continue
            if "envs" in sections:
                bad = [f"python {q['python']}!={rec['python']}"] if q["python"] != rec["python"] else []
                bad += [f"{k} {q['packages'].get(k)}!={v}" for k, v in rec.get("packages", {}).items()
                        if q["packages"].get(k) != v]
                bad += [f"{k}@{(q['vcs'].get(k) or {}).get('commit')}!={v['commit']}"
                        for k, v in rec.get("vcs", {}).items() if (q["vcs"].get(k) or {}).get("commit") != v["commit"]]
                rep.findings.append(Finding(key, "MISMATCH" if bad else "OK", "; ".join(bad) if bad else
                                            f"python {q['python']}, {len(rec.get('packages', {}))} key packages"))
            if "env_freeze" in sections and name in m.get("env_freeze", {}):
                d = _diff_freeze(m["env_freeze"][name], q["freeze"])
                rep.findings.append(Finding(f"env_freeze/{name}", "MISMATCH" if d else "OK",
                                            d or f"{len(q['freeze'])} distributions identical"))
    if "upstream" in sections:
        for name, rec in m.get("upstream", {}).items():
            head = head_of(expand_path(rec["path"], ctx))
            ok = head == rec["pin"]
            rep.findings.append(Finding(f"upstream/{name}", "OK" if ok else "MISMATCH",
                                        f"head {(head or 'none')[:10]}" + ("" if ok else f" != pin {rec['pin'][:10]}")))
    if "files" in sections:
        for rec in m.get("files", []):
            rep.findings.append(_check_file(f"files/{rec['name']}", rec, ctx, fast))
    if "hf_models" in sections:
        for repo_id, rec in m.get("hf_models", {}).items():
            rev, _ = hf_snapshot(repo_id, ctx)
            if rev != rec.get("revision"):
                status = "MISSING" if rev is None else "MISMATCH"
                rep.findings.append(Finding(f"hf_models/{repo_id}", status, f"revision {rev} != {rec.get('revision')}"))
                continue
            sub = [_check_file(f"hf_models/{repo_id}/{Path(f['path']).name}", f, ctx, fast) for f in rec["files"]]
            bad = [s for s in sub if s.status != "OK"]
            rep.findings.extend(bad)
            if not bad:
                rep.findings.append(Finding(f"hf_models/{repo_id}", "OK",
                                            f"revision {(rev or '')[:12]} ({len(sub)} files)"))
    now = host_info()
    for k, v in (m.get("host") or {}).items():
        if now.get(k) != v:
            rep.findings.append(Finding(f"host/{k}", "INFO", f"{now.get(k)} (manifest: {v})"))
    return rep


# -------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code (0 ok, 1 mismatch, 2 usage error).

    Example:
        >>> import tempfile
        >>> main(["--check", "--manifest", str(Path(tempfile.mkdtemp()) / "none.yaml")])
        VERSIONS_CHECK: FAIL (manifest not found: none.yaml)
        1
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="read the host and write the manifest")
    mode.add_argument("--check", action="store_true", help="compare the host with the manifest")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help="manifest path (relative to --root)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help="repo root")
    ap.add_argument("--fast", action="store_true", help="--check: compare sizes only, no hashing")
    ap.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS), help="--check: sections")
    ap.add_argument("--quiet", action="store_true", help="--check: print only non-OK lines and the verdict")
    a = ap.parse_args(argv)
    ctx = Ctx.from_env(Path(a.root))
    path = Path(a.manifest) if Path(a.manifest).is_absolute() else ctx.root / a.manifest
    if a.write:
        m = build_manifest(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_manifest(m))
        n_hash = sum(f["hashed"] for f in m["files"]) + sum(len(v["files"]) for v in m["hf_models"].values())
        print(f"VERSIONS_WRITE: {contract_path(path, ctx)} (envs {sum(e['present'] for e in m['envs'].values())}"
              f"/{len(m['envs'])}, upstream {len(m['upstream'])}, files {len(m['files'])}, "
              f"hf_models {len(m['hf_models'])}, hashed {n_hash})")
        return 0
    if not path.is_file():
        print(f"VERSIONS_CHECK: FAIL (manifest not found: {path.name})")
        return 1
    rep = check_manifest(yaml.safe_load(path.read_text()), ctx, fast=a.fast, sections=a.sections)
    for f in rep.findings:
        if not a.quiet or f.status != "OK":
            print(f)
    verdict = "PASS" if rep.failed == 0 else "FAIL"
    print(f"VERSIONS_CHECK: {verdict} ({rep.failed} mismatches, {rep.checked} checked{', fast' if a.fast else ''})")
    return 0 if rep.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
