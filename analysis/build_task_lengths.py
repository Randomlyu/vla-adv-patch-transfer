"""build_task_lengths.py

Derive the per-task reference length L_ref used by the patch-exposure schedule
(--expose_mode early/late + --task_lengths) from a CLEAN run of metrics.jsonl.

Definition (per command A2)
--------------------------
L_ref(task) = median of ``steps`` over that task's successful episodes
              (success == true and invalid == false).

If a task has no successful episode, it inherits the suite-wide median of successful
``steps`` and its task_id is listed under ``"_fallback"`` in the output JSON.

Output
------
``{"0": 74, "1": 81.5, ..., "_fallback": [7]}``

Keys are task_id strings (JSON object keys); ``_fallback`` is metadata and is ignored by
the evaluator's --task_lengths loader (any key starting with ``_`` is skipped).

Usage
-----
    python analysis/build_task_lengths.py --metrics runs/<run_id_clean>/metrics.jsonl
    python analysis/build_task_lengths.py --metrics runs/<rid>/metrics.jsonl --out /tmp/task_lengths.json

Standard library only; runs on a laptop with no torch / LIBERO installed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional


def load_rows(path: Path) -> List[dict]:
    """Read metrics.jsonl into a list of dicts, skipping blank lines."""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise SystemExit(f"{path}:{lineno}: invalid JSON ({err})")
    return rows


def collect_success_steps(rows: List[dict]) -> Dict[int, List[int]]:
    """Map task_id -> list of ``steps`` from successful, non-invalid episodes."""
    per_task: Dict[int, List[int]] = {}
    for row in rows:
        # Count every task_id that appears in the run, even if it never succeeded,
        # because such tasks still need an entry (filled by the fallback below).
        task_id = int(row["task_id"])
        per_task.setdefault(task_id, [])
        if row.get("invalid") or not row.get("success"):
            continue
        steps = row.get("steps")
        if steps is None:
            raise SystemExit(f"metrics row for task {task_id} has no 'steps' field: {row}")
        per_task[task_id].append(int(steps))
    return per_task


def build_lengths(rows: List[dict]) -> Dict[str, object]:
    """Return the task_lengths mapping (task_id -> L_ref) plus the ``_fallback`` list."""
    per_task = collect_success_steps(rows)
    if not per_task:
        raise SystemExit("metrics.jsonl contains no episode rows; nothing to compute")

    all_success_steps = [steps for steps_list in per_task.values() for steps in steps_list]
    if not all_success_steps:
        raise SystemExit(
            "no successful episode in this run; the suite-wide fallback median is undefined "
            "(pick a clean run with at least one success per suite)"
        )
    suite_median = statistics.median(all_success_steps)

    lengths: Dict[str, object] = {}
    fallback: List[int] = []
    for task_id in sorted(per_task):
        steps_list = per_task[task_id]
        if steps_list:
            lengths[str(task_id)] = statistics.median(steps_list)
        else:
            lengths[str(task_id)] = suite_median
            fallback.append(task_id)
    lengths["_fallback"] = fallback
    return lengths


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build task_lengths.json from a clean metrics.jsonl")
    parser.add_argument("--metrics", required=True, help="runs/<run_id>/metrics.jsonl of the clean run")
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path (default: task_lengths.json next to metrics.jsonl)",
    )
    args = parser.parse_args(argv)

    metrics_path = Path(args.metrics).expanduser().resolve()
    if not metrics_path.is_file():
        raise SystemExit(f"--metrics does not exist: {metrics_path}")
    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else metrics_path.parent / "task_lengths.json"
    )

    rows = load_rows(metrics_path)
    lengths = build_lengths(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(lengths, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fallback = lengths.get("_fallback", [])
    print(f"episodes read: {len(rows)}")
    print(f"tasks: {len(lengths) - 1}  fallback tasks: {len(fallback)}")
    for task_id in sorted(int(k) for k in lengths if not str(k).startswith("_")):
        marker = " (fallback)" if task_id in fallback else ""
        print(f"  task {task_id}: L_ref={lengths[str(task_id)]}{marker}")
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
