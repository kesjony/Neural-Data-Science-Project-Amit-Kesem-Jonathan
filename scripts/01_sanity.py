"""Figure 1 -- sanity checks, to be run before any model is fit.

Covers both checks Yael asked for, plus two that guard the design:

  (a) vocalization rate over time in one session, with the DLC-derived
      encounter window shaded -- shows that vocalizations are confined to the
      encounter, which is why the analysis is restricted to it
  (b) the same across all seven sessions, so (a) is not a one-off
  (c) positives per cross-validation fold -- a chronological split over a bursty
      signal can hand a fold almost no events, and PR-AUC on such a fold means
      nothing
  (d) how much any single cell knows about the current bin, against a
      circular-shift null -- does anything modulate at all, before we ask a
      model to find it
  (e) positive-bin rate whole-session vs encounter-only -- quantifies the
      confound that the restriction removes

Also writes ``results/fold_report.csv`` and ``results/single_cell_auc.csv``.

    python scripts/01_sanity.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from ndsproj import config, figures  # noqa: E402
from ndsproj.data import build_analysis_frame, load_included_sessions  # noqa: E402
from ndsproj.features import neural_at_lag  # noqa: E402
from ndsproj.splits import blocked_cv, fold_positive_report  # noqa: E402

RATE_BIN_S = 10.0
N_SHIFTS = 300


def voc_rate_trace(session, bin_s: float = RATE_BIN_S):
    """Vocalization onsets per second, over the whole session."""
    edges = np.arange(session.t[0], session.t[-1] + bin_s, bin_s)
    counts, _ = np.histogram(session.voc_onsets, bins=edges)
    return edges[:-1] + bin_s / 2.0, counts / bin_s


def per_cell_auc(session, frame, lag: int = 0, n_shifts: int = N_SHIFTS, seed: int = config.SEED):
    """How well does each single cell separate vocal from non-vocal bins?

    Reported as the Mann-Whitney AUC of each cell's spike count, against a
    circular-shift null.  Rotating the label vector preserves both its base rate
    and its autocorrelation, which a plain label shuffle would destroy -- and
    with vocalizations this bursty, a plain shuffle gives a null that is far too
    optimistic.

    This replaces a peri-event PSTH as the "does anything modulate at all?"
    check.  A PSTH aligned to bout onsets uses only ~130 events; this uses every
    positive bin, so it is the more sensitive test of the same question.

    Returns ``(auc, null_p95_of_max, pop_p)``:
      auc              (n_cells,) observed AUC per cell
      null_p95_of_max  the 95th percentile of the null's *maximum* |AUC-0.5|,
                       i.e. the threshold a cell must clear after accounting for
                       having looked at every cell
      pop_p            p-value for the population mean |AUC-0.5|
    """
    rng = np.random.default_rng(seed)
    X = neural_at_lag(session, frame.frame_idx, lag)
    y = frame.y.astype(bool)
    n = y.size

    ranks = np.apply_along_axis(rankdata, 0, X)

    def auc_for(mask: np.ndarray) -> np.ndarray:
        n1 = mask.sum()
        return (ranks[mask].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))

    observed = auc_for(y)
    dev = np.abs(observed - 0.5)

    null_max, null_mean = [], []
    for _ in range(n_shifts):
        shift = int(rng.integers(50, n - 50))
        d = np.abs(auc_for(np.roll(y, shift)) - 0.5)
        null_max.append(d.max())
        null_mean.append(d.mean())

    threshold = float(np.percentile(null_max, 95))
    pop_p = float((np.asarray(null_mean) >= dev.mean()).mean())
    return observed, threshold, pop_p


def main() -> int:
    figures.use_project_style()

    sessions = load_included_sessions()
    if not sessions:
        print("No sessions passed the inclusion criteria.", file=sys.stderr)
        return 1
    sessions.sort(key=lambda s: -s.voc_onsets.size)
    frames = {s.name: build_analysis_frame(s) for s in sessions}

    # --- fold report -----------------------------------------------------
    fold_rows, folds_by_session = [], {}
    for s in sessions:
        folds = blocked_cv(frames[s.name])
        folds_by_session[s.name] = folds
        fold_rows.extend(fold_positive_report(frames[s.name], folds))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_csv = config.RESULTS_DIR / "fold_report.csv"
    with fold_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    thin = [r for r in fold_rows if not r["ok"]]
    print(f"Sessions included: {len(sessions)}")
    print(f"Folds below {config.MIN_POSITIVES_PER_FOLD} positives: {len(thin)}")
    for r in thin:
        print(f"  {r['session']} fold {r['fold']}: {r['pos_test']} positives")

    # --- figure ----------------------------------------------------------
    fig = plt.figure(figsize=(9.5, 8.2))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.15, 1.0], hspace=0.6, wspace=0.45)

    example = sessions[0]

    # (a) one session, vocalization rate over time
    ax = fig.add_subplot(gs[0, :])
    t_rate, rate = voc_rate_trace(example)
    start_s, end_s = example.encounter_seconds
    ax.axvspan(
        start_s, end_s, color=figures.PALETTE["encounter"], alpha=0.13,
        label="encounter (from DLC)",
    )
    ax.plot(t_rate, rate, color=figures.PALETTE["positive"], label="vocalization rate")
    ax.set_xlabel("time in session (s)")
    ax.set_ylabel("onsets / s")
    ax.set_title(
        f"(a)  {example.name}: vocalizations occur only inside the encounter window",
        loc="left",
    )
    ax.set_xlim(0, example.t[-1])
    ax.legend(loc="upper right")

    # (b) all sessions, normalised rate as a heatmap
    ax = fig.add_subplot(gs[1, :])
    max_t = max(s.t[-1] for s in sessions)
    edges = np.arange(0, max_t + RATE_BIN_S, RATE_BIN_S)
    image = np.full((len(sessions), edges.size - 1), np.nan)
    for i, s in enumerate(sessions):
        counts, _ = np.histogram(s.voc_onsets, bins=edges)
        peak = counts.max()
        image[i] = counts / peak if peak else 0.0
    im = ax.imshow(
        image, aspect="auto", origin="upper", cmap="magma",
        extent=(0, max_t, len(sessions) - 0.5, -0.5), interpolation="nearest",
    )
    for i, s in enumerate(sessions):
        a, b = s.encounter_seconds
        ax.plot([a, b], [i, i], color="#37B6FF", lw=2.4, solid_capstyle="butt")
    ax.set_yticks(range(len(sessions)))
    ax.set_yticklabels([s.name for s in sessions])
    ax.set_xlabel("time in session (s)")
    ax.set_title(
        "(b)  same in every session; blue bar = DLC-derived encounter window",
        loc="left",
    )
    ax.grid(False)
    fig.colorbar(im, ax=ax, pad=0.01, label="rate (peak-normalised)")

    # (c) positives per fold
    ax = fig.add_subplot(gs[2, 0])
    width = 0.8 / config.N_FOLDS
    for k in range(config.N_FOLDS):
        counts = [
            next(r["pos_test"] for r in fold_rows if r["session"] == s.name and r["fold"] == k)
            for s in sessions
        ]
        offset = (k - (config.N_FOLDS - 1) / 2) * width
        ax.bar(
            np.arange(len(sessions)) + offset, counts, width=width,
            color=plt.cm.viridis(k / max(config.N_FOLDS - 1, 1)),
            label=f"fold {k}",
        )
    ax.axhline(
        config.MIN_POSITIVES_PER_FOLD, color=figures.PALETTE["null"],
        ls="--", lw=1, label=f"min {config.MIN_POSITIVES_PER_FOLD}",
    )
    ax.set_yscale("log")
    ax.set_xticks(range(len(sessions)))
    ax.set_xticklabels([s.name.replace("_Female", "F") for s in sessions], rotation=60, ha="right")
    ax.set_ylabel("positive bins in test block")
    ax.set_title("(c)  positives per CV fold", loc="left")
    ax.legend(ncol=2, fontsize=6)

    # (d) how much any single cell knows, against a circular-shift null
    ax = fig.add_subplot(gs[2, 1])
    print("\nSingle-cell discriminability, vocal vs non-vocal bins (lag 0):")
    print(f"  {'session':<14}{'max AUC':>9}{'null p95':>10}{'n > null':>9}{'pop p':>8}")
    auc_rows = []
    for i, s in enumerate(sessions):
        auc, threshold, pop_p = per_cell_auc(s, frames[s.name])
        n_above = int((np.abs(auc - 0.5) > threshold).sum())
        auc_rows.append(
            {
                "session": s.name,
                "mouse": s.mouse,
                "n_cells": s.n_cells,
                "max_auc": round(float(0.5 + np.abs(auc - 0.5).max()), 4),
                "null_p95_auc": round(float(0.5 + threshold), 4),
                "n_cells_above_null": n_above,
                "population_p": round(pop_p, 4),
            }
        )
        print(
            f"  {s.name:<14}{0.5 + np.abs(auc - 0.5).max():>9.3f}"
            f"{0.5 + threshold:>10.3f}{n_above:>9}{pop_p:>8.3f}"
        )
        jitter = (np.random.default_rng(i).random(auc.size) - 0.5) * 0.55
        ax.scatter(
            i + jitter, auc, s=3, alpha=0.4, lw=0,
            color=figures.MOUSE_COLORS.get(s.mouse, figures.PALETTE["neural"]),
        )
        ax.plot(
            [i - 0.38, i + 0.38], [0.5 + threshold] * 2,
            color=figures.PALETTE["null"], lw=1.2,
        )
        ax.plot(
            [i - 0.38, i + 0.38], [0.5 - threshold] * 2,
            color=figures.PALETTE["null"], lw=1.2,
        )
    ax.axhline(0.5, color="k", lw=0.7)
    ax.set_xticks(range(len(sessions)))
    ax.set_xticklabels(
        [s.name.replace("_Female", "F") for s in sessions], rotation=60, ha="right"
    )
    ax.set_ylabel("per-cell AUC (voc vs no-voc)")
    ax.set_title("(d)  single-cell information\n      grey = circular-shift null", loc="left")

    auc_csv = config.RESULTS_DIR / "single_cell_auc.csv"
    with auc_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(auc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(auc_rows)

    # (e) the confound the encounter restriction removes
    ax = fig.add_subplot(gs[2, 2])
    whole, encounter = [], []
    for s in sessions:
        f_all = build_analysis_frame(s, restrict_to_encounter=False)
        whole.append(100 * f_all.base_rate)
        encounter.append(100 * frames[s.name].base_rate)
    x = np.arange(len(sessions))
    ax.bar(x - 0.2, whole, width=0.4, color=figures.PALETTE["null"], label="whole session")
    ax.bar(
        x + 0.2, encounter, width=0.4,
        color=figures.PALETTE["positive"], label="encounter only",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([s.name.replace("_Female", "F") for s in sessions], rotation=60, ha="right")
    ax.set_ylabel("positive bins (%)")
    ax.set_title("(e)  base rate before / after restriction", loc="left")
    ax.legend()

    path = figures.save(fig, "fig1_sanity")
    print(f"\nWrote {fold_csv}")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
