#!/usr/bin/env python3
"""M2: re-key a motion bank index to ``<skill>:<bundle>`` keys (``motiongen.cache.bank_rekey``; any env, no GPU).

  .envs/sonic/bin/python scripts/tools/rekey_bank.py runs/motiongen/bank/v1 runs/motiongen/bank_pick/v1 [--dry-run]

Pre-M2 keys (``<skill>`` for the press bank, ``<skill>:<pick_profile>`` for the pick bank) become the bundle key of
``configs/motiongen/profiles.yaml``; the old key is kept as ``legacy_skill_id``. Entry ids and npz files are not touched,
and ``index.json`` is backed up to ``index.pre_m2.json`` first. Optional: ``bank_only`` reads both key forms.
Cache entries (``runs/motiongen/cache``) are not re-keyed: their M2 key includes the skill's spec hash, so they miss once
and are regenerated.
"""
import argparse
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("banks", nargs="+", help="bank version dirs (each with index.json)")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

from agentic_humanoids.motiongen.cache import MotionBank, bank_rekey  # noqa: E402

for d in a.banks:
    root = Path(d)
    if not (root / "index.json").exists():
        print(json.dumps({"bank": d, "error": "no index.json"}))
        continue
    bank = MotionBank(root)
    n = bank_rekey(bank)
    if not a.dry_run and n["rekeyed"]:
        shutil.copy2(root / "index.json", root / "index.pre_m2.json")
        bank.save()
    print(json.dumps({"bank": d, **n, "written": bool(not a.dry_run and n["rekeyed"])}))
