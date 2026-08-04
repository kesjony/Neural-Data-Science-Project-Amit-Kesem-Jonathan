"""Screen all 33 sessions against the inclusion criteria.

Writes ``results/session_inventory.csv`` -- one row per session, with the reason
any session was excluded.  This table is the reproducibility artifact and goes
into the report; it is also the first thing to run after cloning.

    python scripts/00_inventory.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ndsproj import config  # noqa: E402
from ndsproj.data import (  # noqa: E402
    SessionUnusable,
    _parse_name,
    bout_onsets,
    build_analysis_frame,
    load_session,
    session_paths,
)

COLUMNS = [
    "session",
    "mouse",
    "stim",
    "index",
    "included",
    "exclusion_reason",
    "n_cells",
    "n_frames",
    "duration_s",
    "n_vocalizations",
    "encounter_start_s",
    "encounter_end_s",
    "encounter_frac",
    "voc_outside_encounter",
    "voc_outside_pct",
    "n_bins",
    "base_rate",
    "n_positive_bins",
    "n_bout_onsets",
    "voc_sync_time",
    "areas",
]


def inventory_row(path: Path) -> dict:
    """One row: either a loaded session's statistics, or why it was excluded."""
    try:
        mouse, stim, index = _parse_name(path)
    except SessionUnusable:
        mouse, stim, index = "", "", ""

    row = {c: "" for c in COLUMNS}
    row.update(
        {"session": path.stem, "mouse": mouse, "stim": stim, "index": index, "included": 0}
    )

    try:
        session = load_session(path)
        frame = build_analysis_frame(session)
    except SessionUnusable as exc:
        # Strip the "name: " prefix the exception carries, it duplicates the column.
        row["exclusion_reason"] = str(exc).split(": ", 1)[-1]
        return row

    start_s, end_s = session.encounter_seconds
    duration = float(session.t[-1] - session.t[0])
    areas, counts = np.unique(session.area_group, return_counts=True)
    order = np.argsort(-counts)

    # How well does the DLC-derived window contain the audio?  The window is
    # defined without touching the vocalizations, so this is an independent
    # check on it -- a large value would mean the window is mis-detected.
    outside = int(
        np.sum((session.voc_onsets < start_s) | (session.voc_onsets > end_s))
    )

    row.update(
        {
            "included": 1,
            "exclusion_reason": "",
            "n_cells": session.n_cells,
            "n_frames": session.n_frames,
            "duration_s": round(duration, 1),
            "n_vocalizations": int(session.voc_onsets.size),
            "encounter_start_s": round(start_s, 1),
            "encounter_end_s": round(end_s, 1),
            "encounter_frac": round((end_s - start_s) / duration, 3),
            "voc_outside_encounter": outside,
            "voc_outside_pct": round(100.0 * outside / session.voc_onsets.size, 2),
            "n_bins": frame.n_bins,
            "base_rate": round(frame.base_rate, 4),
            "n_positive_bins": int(frame.y.sum()),
            "n_bout_onsets": int(bout_onsets(session.voc_onsets).size),
            "voc_sync_time": session.voc_sync_time,
            "areas": " ".join(f"{areas[i]}:{counts[i]}" for i in order),
        }
    )
    return row


def main() -> int:
    paths = session_paths()
    if not paths:
        print(f"No .mat files found in {config.DATA_DIR}", file=sys.stderr)
        return 1

    rows = [inventory_row(p) for p in paths]

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "session_inventory.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    included = [r for r in rows if r["included"] == 1]
    excluded = [r for r in rows if r["included"] == 0]

    print(f"Scanned {len(rows)} sessions in {config.DATA_DIR}")
    print(
        f"Criteria: mouse in {config.INCLUDE_MICE}, stim in {config.INCLUDE_STIM}, "
        f"all required fields present, >= {config.MIN_VOCALIZATIONS} vocalizations, "
        f"contiguous encounter window\n"
    )
    header = (
        f"{'session':<16}{'nvoc':>6}{'cells':>6}{'bins':>6}{'base%':>7}"
        f"{'bouts':>6}{'outside%':>9}  encounter"
    )
    print(f"INCLUDED ({len(included)}):")
    print("  " + header)
    for r in sorted(included, key=lambda r: -int(r["n_vocalizations"])):
        print(
            f"  {r['session']:<16}{r['n_vocalizations']:>6}{r['n_cells']:>6}"
            f"{r['n_bins']:>6}{100 * float(r['base_rate']):>7.1f}"
            f"{r['n_bout_onsets']:>6}{r['voc_outside_pct']:>9.2f}  "
            f"{r['encounter_start_s']:.0f}-{r['encounter_end_s']:.0f}s"
        )
    worst = max(included, key=lambda r: float(r["voc_outside_pct"]))
    print(
        f"\n  'outside%' = vocalizations falling outside the DLC-derived encounter "
        f"window.\n  The window never sees the audio, so this is an independent check "
        f"on it.\n  Worst case: {worst['session']} at {worst['voc_outside_pct']}%."
    )

    print(f"\nEXCLUDED ({len(excluded)}):")
    for r in sorted(excluded, key=lambda r: r["session"]):
        print(f"  {r['session']:<16} {r['exclusion_reason']}")

    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
