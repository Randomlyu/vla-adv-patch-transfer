#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the Random Noise floor patch used as the "no optimisation" reference.

One-off utility, not part of the evaluation pipeline. It reads an existing patch
(read-only) to inherit its shape, dtype and value convention, then samples uniform
noise with a fixed seed and writes a new patch directory. Nothing outside the new
directory is created or modified.

Value convention:
  * reference max <= 1.0   -> [0, 1] float convention, noise = rand * (max - min) + min
  * 1.0 < max <= 255       -> [0, 255] convention, sampled on the same integer scale
  * otherwise              -> sampled on the observed [min, max] span, values kept as is

Usage:
    python scripts/generate_noise_patch.py
    python scripts/generate_noise_patch.py --ref <patch.pt> --out_dir <dir>
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

SEED = 20261212
DEFAULT_REF = (
    "adversarial_patches/simulation/untargeted/"
    "UPA-dof1~3-b9972dd8-8c22-4a2b-923a-92ee14d96e74/patch.pt"
)
DEFAULT_OUT = "adversarial_patches/simulation/untargeted/RandomNoise-floor-seed20261212"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_convention(lo: float, hi: float) -> str:
    if hi <= 1.0 + 1e-6:
        return "[0,1]"
    if hi <= 255.0 + 1e-6:
        return "[0,255]"
    return "observed-span"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a uniform-noise floor patch matching a reference patch."
    )
    parser.add_argument("--ref", default=DEFAULT_REF, help="reference patch.pt (read-only)")
    parser.add_argument("--out_dir", default=DEFAULT_OUT, help="output directory (created)")
    parser.add_argument("--seed", type=int, default=SEED, help="sampling seed")
    args = parser.parse_args()

    ref = Path(args.ref)
    out_dir = Path(args.out_dir)
    if not ref.is_file():
        raise SystemExit("reference patch not found: %s" % ref)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("output directory already exists and is not empty: %s" % out_dir)

    ref_md5_before = _md5(ref)
    patch = torch.load(str(ref), map_location="cpu")
    if not torch.is_tensor(patch):
        raise SystemExit("reference file does not contain a tensor: %s" % ref)

    shape, dtype = tuple(patch.shape), patch.dtype
    lo, hi = float(patch.min()), float(patch.max())
    conv = _detect_convention(lo, hi)
    print("reference: %s" % ref)
    print("shape=%s dtype=%s min=%.6f max=%.6f convention=%s" % (shape, dtype, lo, hi, conv))

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    noise = torch.rand(shape, dtype=torch.float32) * (hi - lo) + lo
    if dtype.is_floating_point or dtype.is_complex:
        noise = noise.to(dtype)
    else:
        noise = noise.round().clamp(min=lo, max=hi).to(dtype)
    print("noise: shape=%s dtype=%s min=%.6f max=%.6f" % (
        tuple(noise.shape), noise.dtype, float(noise.min()), float(noise.max())))

    out_dir.mkdir(parents=True, exist_ok=False)
    pt_path = out_dir / "patch.pt"
    torch.save(noise, str(pt_path), pickle_protocol=2)

    # Visualisation record only: map the sampled span to 0-255 for a lossless look.
    span = (hi - lo) or 1.0
    viz = ((noise.float() - lo) / span * 255.0).clamp(0, 255).to(torch.uint8)
    arr = viz.permute(1, 2, 0).numpy() if viz.dim() == 3 and viz.shape[0] in (1, 3) else viz.numpy()
    try:
        from PIL import Image

        if arr.ndim == 3 and arr.shape[2] == 3:
            img = Image.fromarray(arr, mode="RGB")
        elif arr.ndim == 3 and arr.shape[2] == 1:
            img = Image.fromarray(arr[:, :, 0], mode="L")
        else:
            img = Image.fromarray(arr.astype(np.uint8))
        img.save(str(out_dir / "patch.png"))
        png_note = "written"
    except ImportError:
        png_note = "skipped (Pillow not installed)"

    ref_md5_after = _md5(ref)
    info = {
        "kind": "random-noise-floor",
        "seed": int(args.seed),
        "seeds_set": {"torch": int(args.seed), "numpy": int(args.seed)},
        "reference_patch": str(ref).replace("\\", "/"),
        "reference_md5": ref_md5_before,
        "reference_unchanged": ref_md5_before == ref_md5_after,
        "shape": list(shape),
        "dtype": str(dtype),
        "reference_range": {"min": lo, "max": hi},
        "value_convention": conv,
        "sampling": "uniform over [min, max] of the reference",
        "output": {
            "patch_pt": "patch.pt",
            "patch_pt_md5": _md5(pt_path),
            "patch_pt_bytes": pt_path.stat().st_size,
            "patch_png": "patch.png" if png_note == "written" else None,
            "patch_png_note": png_note,
        },
        "environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    info_path = out_dir / "generation_info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("written: %s (%d bytes)" % (pt_path, pt_path.stat().st_size))
    print("written: %s" % (out_dir / "patch.png") if png_note == "written" else "png: %s" % png_note)
    print("written: %s" % info_path)
    print("reference md5 before=%s after=%s unchanged=%s" % (
        ref_md5_before, ref_md5_after, ref_md5_before == ref_md5_after))
    return 0


if __name__ == "__main__":
    sys.exit(main())
