"""Where the pipeline's artifacts live, and the two experiment switches.

TIP_BACKBONE   dinov2 (reported) | dinov3 | dinov3-512    backbone of the tip locator
TIP_PRECISION  fp32 (reported) | fp16                      precision of the backbone forward pass

The reported configuration writes to $PSCRATCH/finalproject/dino/geometric. Any other
combination writes to its own folder, so the reported artifacts are never overwritten.
"""
import os
from pathlib import Path

SCRATCH = Path(os.environ["PSCRATCH"]) / "finalproject"
VARIANT = os.environ.get("TIP_BACKBONE", "dinov2")
PRECISION = os.environ.get("TIP_PRECISION", "fp32")
if PRECISION not in ("fp32", "fp16"):
    raise ValueError(f"TIP_PRECISION must be fp32 or fp16, got {PRECISION}")
_tag = "".join(f"_{name}" for name, default in ((VARIANT, "dinov2"), (PRECISION, "fp32")) if name != default)
WORK = SCRATCH / f"dino/geometric{_tag}"
