"""Runs TrajGen's OmniControl sampler (sample.generate) without SMPL files.

TrajGen's model constructor instantiates an SMPL body model, which needs the
registration-only SMPL_NEUTRAL.pkl and the unmaintained `chumpy` package
(broken on numpy >= 1.24). For HumanML3D, the sampler emits joint positions
("xyz" representation): the SMPL layer is constructed but never evaluated. We
replace it with an inert module, which leaves the generated motions unchanged.
Evaluating it raises, so a code path that does need SMPL fails loudly instead
of silently producing wrong output.

Run with a TrajGen working copy as the current directory, and that directory
on PYTHONPATH (TrajGen's packages are namespace packages resolved from cwd):

  cd runs/trajgen/<run>/TrajGen
  PYTHONPATH=$PWD python <this file> --model_path ... --task pick ...
"""

from collections.abc import Sequence
import runpy
import sys
from typing import Any, NoReturn

import torch


class NullSmpl(torch.nn.Module):
  """Parameter-free stand-in for TrajGen's SMPL layer.

  Supports the module operations the sampler applies (eval, train, to).
  """

  @property
  def num_betas(self) -> NoReturn:
    """Raises: non-xyz paths read this before calling the model."""
    self.forward()

  def forward(self, *args: Any, **kwargs: Any) -> NoReturn:
    """Always raises: the xyz pipeline must never evaluate SMPL.

    Raises:
      RuntimeError: Always.
    """
    del args, kwargs  # Unused.
    raise RuntimeError(
        "NullSmpl was evaluated; this pose representation needs the real SMPL"
        " body model (TrajGen/body_models/smpl)."
    )


def _install_null_smpl() -> None:
  """Swaps the SMPL class referenced by TrajGen's Rotation2xyz."""
  from model import rotation2xyz  # pylint: disable=g-import-not-at-top

  rotation2xyz.SMPL = NullSmpl


def main(argv: Sequence[str]) -> None:
  """Installs the stand-in, then runs `python -m sample.generate argv`.

  Args:
    argv: Arguments for sample.generate, without the program name.
  """
  _install_null_smpl()
  sys.argv = ["sample.generate", *argv]
  runpy.run_module("sample.generate", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
  main(sys.argv[1:])
