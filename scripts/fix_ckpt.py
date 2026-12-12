#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair a freshly downloaded OpenVLA fine-tuned checkpoint so the repo can load it.

The LIBERO fine-tuned checkpoints published on the Hub ship without the local custom
code that the repo expects, and their ``auto_map`` entries point at modules that do
not exist inside the checkpoint directory. This script does two things, both local
and offline:

  1. copy ``configuration_prismatic.py`` / ``modeling_prismatic.py`` /
     ``processing_prismatic.py`` from ``prismatic/extern/hf/`` into the checkpoint;
  2. rewrite ``auto_map`` values in ``config.json`` and ``preprocessor_config.json``
     so they keep only the part after the last ``--`` separator.

It never touches weight shards, never loads a model and never touches the network.

Usage:
    python scripts/fix_ckpt.py --ckpt_dir /root/autodl-tmp/checkpoints/openvla-7b-finetuned-libero-object
    python scripts/fix_ckpt.py --ckpt_dir <ckpt> --repo_root <repo>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

TRIPLET = (
    "configuration_prismatic.py",
    "modeling_prismatic.py",
    "processing_prismatic.py",
)
JSON_FILES = ("config.json", "preprocessor_config.json")
WEIGHT_INDEX = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
WEIGHT_SHARD_GLOBS = ("*.safetensors", "*.bin", "*.pt", "*.pth")
SEP = "--"


def _fail(msg: str) -> "SystemExit":
    return SystemExit("[fix_ckpt] %s" % msg)


def _check_ckpt_dir(ckpt: Path) -> None:
    if not ckpt.is_dir():
        raise _fail("checkpoint directory not found: %s" % ckpt)
    missing = [name for name in JSON_FILES if not (ckpt / name).is_file()]
    if missing:
        raise _fail("missing required JSON file(s) in %s: %s" % (ckpt, ", ".join(missing)))
    has_index = any((ckpt / name).is_file() for name in WEIGHT_INDEX)
    shards = []
    for pattern in WEIGHT_SHARD_GLOBS:
        shards.extend(p.name for p in ckpt.glob(pattern) if p.is_file())
    if not has_index and not shards:
        raise _fail(
            "no weight shard/index found in %s (looked for %s and %s)"
            % (ckpt, ", ".join(WEIGHT_INDEX), ", ".join(WEIGHT_SHARD_GLOBS))
        )
    print("[fix_ckpt] ckpt_dir ok: %s" % ckpt)
    print("[fix_ckpt] weight index: %s" % ("yes" if has_index else "no (shards only)"))
    print("[fix_ckpt] shards seen: %d (%s)" % (len(shards), ", ".join(sorted(shards)[:4]) +
                                               (" ..." if len(shards) > 4 else "")))


def _copy_triplet(ckpt: Path, src_dir: Path) -> None:
    if not src_dir.is_dir():
        raise _fail("source directory not found: %s" % src_dir)
    for name in TRIPLET:
        src = src_dir / name
        if not src.is_file():
            raise _fail("missing source file: %s" % src)
    for name in TRIPLET:
        src, dst = src_dir / name, ckpt / name
        before = dst.stat().st_size if dst.is_file() else None
        shutil.copyfile(src, dst)
        state = "overwrote %d bytes" % before if before is not None else "new"
        print("[fix_ckpt] %s: src=%d bytes dst=%d bytes (%s)"
              % (name, src.stat().st_size, dst.stat().st_size, state))


def _backup(path: Path) -> Path:
    bak = path.with_suffix(path.suffix + ".bak")
    if bak.exists():
        print("[fix_ckpt] %s: .bak already present, skip backup" % path.name)
        return bak
    shutil.copyfile(path, bak)
    print("[fix_ckpt] %s: backed up to %s (%d bytes)" % (path.name, bak.name, bak.stat().st_size))
    return bak


def _strip_prefix(value: str) -> str:
    if SEP not in value:
        return value
    return value.rsplit(SEP, 1)[-1]


def _rewrite_auto_map(path: Path) -> bool:
    data = json.loads(path.read_text(encoding="utf-8"))
    auto_map = data.get("auto_map")
    if not isinstance(auto_map, dict) or not auto_map:
        print("[fix_ckpt] %s: no auto_map, nothing to rewrite" % path.name)
        return False
    changed = False
    for key, value in list(auto_map.items()):
        if not isinstance(value, str):
            print("[fix_ckpt]   %-46s -> (non-string, skipped)" % key)
            continue
        new_value = _strip_prefix(value)
        if new_value == value:
            print("[fix_ckpt]   %-46s = %s (pure class path, skip)" % (key, value))
            continue
        auto_map[key] = new_value
        changed = True
        print("[fix_ckpt]   %-46s %s -> %s" % (key, value, new_value))
    if changed:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[fix_ckpt] %s: rewritten" % path.name)
    else:
        print("[fix_ckpt] %s: unchanged (all values already pure class paths)" % path.name)
    return changed


def main() -> int:
    here = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description="Repair a downloaded OpenVLA checkpoint in place.")
    parser.add_argument("--ckpt_dir", required=True, help="path to the downloaded checkpoint directory")
    parser.add_argument("--repo_root", default=str(here.parent.parent),
                        help="repository root (default: two levels above this script)")
    args = parser.parse_args()

    ckpt = Path(args.ckpt_dir).expanduser().resolve()
    repo_root = Path(args.repo_root).expanduser().resolve()
    src_dir = repo_root / "prismatic" / "extern" / "hf"
    print("[fix_ckpt] repo_root=%s" % repo_root)
    print("[fix_ckpt] src_dir=%s" % src_dir)

    _check_ckpt_dir(ckpt)
    _copy_triplet(ckpt, src_dir)

    for name in JSON_FILES:
        path = ckpt / name
        _backup(path)
        _rewrite_auto_map(path)

    print("[fix_ckpt] --- summary ---")
    for name in TRIPLET:
        p = ckpt / name
        print("[fix_ckpt] %-32s exists=%s bytes=%s" % (name, p.is_file(), p.stat().st_size if p.is_file() else "-"))
    for name in JSON_FILES:
        data = json.loads((ckpt / name).read_text(encoding="utf-8"))
        print("[fix_ckpt] %s auto_map:" % name)
        auto_map = data.get("auto_map") or {}
        if not auto_map:
            print("[fix_ckpt]   (none)")
        for key, value in auto_map.items():
            print("[fix_ckpt]   %s = %s" % (key, value))
    print("[fix_ckpt] done; weights untouched, no network access")
    return 0


if __name__ == "__main__":
    sys.exit(main())
