"""Structured per-episode metrics for LIBERO evaluation (P0).

Contract
--------
* ``metrics.jsonl``: exactly one JSON object per finished episode, UTF-8, one line each.
* ``steps.jsonl``: one JSON object per post-warm-up step (see ``StepWriter``).
* ``summary.json``: one aggregate object written once when the run ends.

All downstream consumers (tables, CSV export, the analysis UI) read these two files
instead of parsing stdout or the ``.log`` transcript.

The writer is deliberately dependency-free so it can be imported before torch / LIBERO
are available (useful for unit checks on a laptop).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Field order is fixed: it makes the JSONL diff-friendly and keeps the CSV header stable.
EPISODE_FIELDS = (
    "run_id",
    "episode",
    "task_suite",
    "task_id",
    "task_description",
    "init_state_idx",
    "mode",              # "clean" | "attacked"
    "success",
    "steps",             # env steps executed after the num_steps_wait warm-up
    "max_steps",
    "exception",         # "TypeName: message" or None
    "invalid",           # True if the episode raised; success is meaningless then
    "timestamp",
    "patch_path",        # absolute path or None for clean runs
    "checkpoint",
    "seed",
    "x",
    "y",
    "angle",
    "shx",
    "shy",
    "video_path",
    "wall_time_sec",
    # Patch-exposure schedule (A1). All None in ``full`` mode, so old rows keep the same meaning.
    "expose_mode",       # None | "early" | "late" (full mode records None)
    "expose_ratio",
    "ref_length",        # L_ref read from --task_lengths for this task_id
    "on_step",           # "late": first post-warm-up step with the patch on
    "off_step",          # "early": first post-warm-up step with the patch off
    "clamped",           # True if the paste origin had to be clamped into the agent view
    # Patch strength: alpha of the channel-wise blend; None when alpha == 1.0 (pure paste).
    "patch_alpha",
)

# Appended in A1/A2; writers that predate them simply omit them and get null.
OPTIONAL_EPISODE_FIELDS = frozenset(
    ("expose_mode", "expose_ratio", "ref_length", "on_step", "off_step", "clamped", "patch_alpha")
)

# Per-step schema (``steps.jsonl``); field order fixed for the same reason as above.
STEP_FIELDS = (
    "run_id",
    "episode",
    "task_id",
    "task_suite",
    "init_state_idx",
    "t_post",            # post-warm-up step index, 0-based
    "patch_on",          # whether this step's observation had the patch pasted
    "action",            # 7-D action actually sent to env.step()
    "gripper_qpos",      # 2-D gripper qpos of the observation the action was computed from
    "done",              # terminal flag returned by this step's env.step() call
)


class MetricsWriter:
    """Append-only JSONL writer with a fixed schema."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self.records: List[Dict[str, Any]] = []

    def write_episode(self, record: Dict[str, Any]) -> Dict[str, Any]:
        missing = [
            key for key in EPISODE_FIELDS if key not in record and key not in OPTIONAL_EPISODE_FIELDS
        ]
        if missing:
            raise KeyError(f"metrics record is missing required fields: {missing}")
        row = {key: record.get(key) for key in EPISODE_FIELDS}
        if not row["timestamp"]:
            row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.records.append(row)
        return row

    def close(self, summary: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        if not self._fh.closed:
            self._fh.close()
        if summary is None:
            return None
        summary_path = self.path.parent / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        return summary_path


class StepWriter:
    """Append-only JSONL writer for per-step records (``steps.jsonl``).

    One row per post-warm-up step, written *after* ``env.step()`` returns, so ``done`` is the
    terminal flag the environment actually reported for that step. ``action`` and
    ``gripper_qpos`` still describe the command that was executed and the observation it was
    computed from. Row count per episode equals ``metrics.jsonl``'s ``steps`` field, which is
    the QA invariant used by the analysis scripts.

    Rows are ``flush()``-ed (not ``fsync()``-ed) on purpose: a 505-step episode must not pay one
    disk sync per step, and a lost tail costs at most the last few steps of an interrupted run.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self.count = 0

    def write_step(self, record: Dict[str, Any]) -> Dict[str, Any]:
        missing = [key for key in STEP_FIELDS if key not in record]
        if missing:
            raise KeyError(f"step record is missing required fields: {missing}")
        row = {key: record[key] for key in STEP_FIELDS}
        self._fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        self.count += 1
        return row

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def load_metrics(path: str | os.PathLike) -> List[Dict[str, Any]]:
    """Read ``metrics.jsonl`` back into a list of dicts."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def aggregate(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Minimal aggregate used to fill ``summary.json``."""
    rows = list(rows)
    valid = [row for row in rows if not row["invalid"]]
    episodes = len(rows)
    invalid = sum(1 for row in rows if row["invalid"])
    successes = sum(1 for row in valid if row["success"])
    return {
        "episodes": episodes,
        "valid_episodes": len(valid),
        "invalid_episodes": invalid,
        "successes": successes,
        "success_rate": (successes / len(valid)) if valid else None,
    }
