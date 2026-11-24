"""Upstream reference run for the sampler-equivalence test (032.2).

Runs the *unmodified* upstream ``sample.generate`` (through the SMPL-free launcher stand-in) for N button-press
hints, with ``collate_all`` replaced by a loop over the first N indices of ``wrist_press_button`` (exactly the
per-index calls ``collate_all`` makes for ``--task button_press``). Saves the normalised hint tensor next to
``results.npy`` so our sampler can be fed identical inputs.

Usage (cwd = the read-only TrajGen dir, TrajGen on PYTHONPATH, PYTHONDONTWRITEBYTECODE=1):
  CUDA_VISIBLE_DEVICES=8 python scripts/motiongen/ref_generate.py OUT_DIR N SEED [ddimN]
"""
import importlib.util
import os
import runpy
import sys

out_dir, n, seed = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ckpt = os.path.join(root, "assets/dreamcontrol/omnicontrol_ckpt/model_humanml3d.pt")
os.makedirs(out_dir, exist_ok=True)

spec = importlib.util.spec_from_file_location("omnicontrol_launcher",
                                              os.path.join(root, "scripts/dreamcontrol/omnicontrol_launcher.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

import numpy as np  # noqa: E402
from os.path import join as pjoin  # noqa: E402
import utils.text_control_example as tce  # noqa: E402


def collate_subset(n_frames, dataset, task_name):
    raw_mean = np.load(pjoin("./dataset/humanml_spatial_norm", "Mean_raw.npy"))
    raw_std = np.load(pjoin("./dataset/humanml_spatial_norm", "Std_raw.npy"))
    texts, hints = [], []
    for i in range(n):
        t, h, _ = tce.wrist_press_button(n_frames, raw_mean, raw_std, index=i)
        texts += t
        hints.append(h)
    hints = np.concatenate(hints, axis=0)
    np.save(os.path.join(out_dir, "ref_hints.npy"), hints)
    return texts, hints


tce.collate_all = collate_subset
launcher._install_null_smpl()
argv = ["--model_path", ckpt, "--num_repetitions", "1", "--task", "button_press", "--output_dir", out_dir,
        "--batch_size", "128", "--device", "0", "--seed", str(seed)]
sys.argv = ["sample.generate", *argv]
runpy.run_module("sample.generate", run_name="__main__", alter_sys=True)
