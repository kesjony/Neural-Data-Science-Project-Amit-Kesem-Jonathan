"""Blocked cross-validation in time, with a gap.

Nearby bins are strongly autocorrelated -- both the neural activity and the
vocalizations -- so random bin-level splitting leaks the test set into training.
We cut the encounter window into contiguous blocks and hold out one at a time,
removing a gap of bins on each side of the held-out block so that no training
bin shares a lag window with a test bin.

Yael flagged the specific risk this creates: a chronological split can produce a
block with almost no vocalizations.  ``fold_positive_report`` exists to make
that visible before any model is fit, and ``blocked_cv`` refuses to return folds
that fall below the threshold unless explicitly told not to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .data import AnalysisFrame


@dataclass
class Fold:
    """One outer fold: an inner train/validation split plus a held-out test block."""

    index: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def n_positives(self, y: np.ndarray) -> dict[str, int]:
        return {
            "train": int(y[self.train].sum()),
            "val": int(y[self.val].sum()),
            "test": int(y[self.test].sum()),
        }


def required_gap_bins(
    lags_frames: tuple[int, ...] = None,
    decimate: int = config.DECIMATE,
    vocal_history_bins: int = config.VOCAL_HISTORY_BINS,
) -> int:
    """Smallest gap that keeps a training bin's features clear of a test bin.

    A bin's features reach back ``max(lag)`` frames for the neural design and
    ``vocal_history_bins`` bins for the audio history.  Convert the former to
    bins and take the larger, plus one bin of slack for the centered window.
    """
    if lags_frames is None:
        lags_frames = config.NEURAL_LAGS_FRAMES + config.NEURAL_LAGS_CAUSAL_FRAMES
    neural_bins = int(np.ceil(max(lags_frames) / decimate))
    return int(max(neural_bins, vocal_history_bins) + 1)


def blocked_cv(
    frame: AnalysisFrame,
    n_folds: int = config.N_FOLDS,
    gap_bins: int | None = None,
    val_fraction: float = 0.2,
    min_pos: int = config.MIN_POSITIVES_PER_FOLD,
    target: str = "y",
    strict: bool = False,
) -> list[Fold]:
    """Contiguous-block CV over the analysis grid.

    The grid is cut into ``n_folds`` contiguous blocks.  Each block is held out
    as the test set in turn; the remaining bins, minus a ``gap_bins`` buffer on
    each side of the test block, form the training pool.  The last
    ``val_fraction`` of that pool -- taken contiguously, not at random -- becomes
    the inner validation set used to choose the regularization strength.

    Set ``strict=True`` to raise when a test block has fewer than ``min_pos``
    positives rather than merely flagging it.
    """
    y = getattr(frame, target)
    n = frame.n_bins
    if gap_bins is None:
        gap_bins = required_gap_bins(decimate=frame.meta.get("decimate", config.DECIMATE))

    bounds = np.linspace(0, n, n_folds + 1).astype(int)
    folds: list[Fold] = []
    for i in range(n_folds):
        lo, hi = bounds[i], bounds[i + 1]
        test = np.arange(lo, hi)

        keep = np.ones(n, dtype=bool)
        keep[max(0, lo - gap_bins) : min(n, hi + gap_bins)] = False
        pool = np.flatnonzero(keep)
        if pool.size == 0:
            raise ValueError(
                f"{frame.session_name}: fold {i} has no training bins left after "
                f"a {gap_bins}-bin gap; use fewer folds"
            )

        # Contiguous validation tail, so the inner split is blocked too.
        n_val = max(1, int(round(val_fraction * pool.size)))
        train, val = pool[:-n_val], pool[-n_val:]
        if train.size == 0:
            train, val = pool, pool[:0]

        fold = Fold(index=i, train=train, val=val, test=test)
        n_test_pos = int(y[test].sum())
        if n_test_pos < min_pos:
            message = (
                f"{frame.session_name}: fold {i} test block has {n_test_pos} "
                f"positives (< {min_pos})"
            )
            if strict:
                raise ValueError(message)
        folds.append(fold)

    return folds


def fold_positive_report(
    frame: AnalysisFrame,
    folds: list[Fold],
    target: str = "y",
    min_pos: int = config.MIN_POSITIVES_PER_FOLD,
) -> list[dict]:
    """Per-fold positive counts -- Yael's requested pre-modelling sanity check.

    Run this and look at it *before* fitting anything.  A chronological split
    over a bursty signal can easily hand one fold almost no events, and a PR-AUC
    computed on such a fold is meaningless.
    """
    y = getattr(frame, target)
    rows = []
    for fold in folds:
        counts = fold.n_positives(y)
        rows.append(
            {
                "session": frame.session_name,
                "mouse": frame.mouse,
                "target": target,
                "fold": fold.index,
                "n_train": int(fold.train.size),
                "n_val": int(fold.val.size),
                "n_test": int(fold.test.size),
                "pos_train": counts["train"],
                "pos_val": counts["val"],
                "pos_test": counts["test"],
                "test_base_rate": float(y[fold.test].mean()) if fold.test.size else 0.0,
                "ok": counts["test"] >= min_pos,
            }
        )
    return rows


def pooled_predictions(
    frame: AnalysisFrame, folds: list[Fold], predict
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate out-of-fold predictions across all test blocks.

    Scoring the pooled vector is more stable than averaging per-fold PR-AUC when
    some folds carry few positives -- which, given how bursty vocalizations are,
    they will.  ``predict(fold) -> probabilities for fold.test`` is supplied by
    whoever owns the model.

    Returns ``(y_true, y_score)`` in test-block order.
    """
    y_true, y_score = [], []
    for fold in folds:
        y_true.append(frame.y[fold.test])
        y_score.append(np.asarray(predict(fold), dtype=float).ravel())
    return np.concatenate(y_true), np.concatenate(y_score)
