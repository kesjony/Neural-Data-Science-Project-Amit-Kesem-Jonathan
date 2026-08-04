"""Model inputs: lagged neural activity, vocal history, time, behaviour.

The four input types in ``main.tex`` map onto the builders here:

    baseline 1  time-only              -> time_features
    baseline 2  vocal-history-only     -> vocal_history
    model 1     neural-only            -> neural_design  (current + previous)
    model 2     neural + vocal-history -> hstack of the two

Lag convention -- the one thing in this project that is easy to get wrong:

``spikeCounts100ms[:, i]`` is a *centered* 100 ms window spanning
``[t_i - 49.8 ms, t_i + 49.8 ms)``.  Taking the column ``k`` frames earlier
gives a window over ``[t - 33.23k - 49.8 ms, t - 33.23k + 49.8 ms)``, which
ends before the target bin only when ``k >= 2``.  ``k = 0`` therefore includes
~50 ms of future spikes.  That is fine for the decoding claim and fatal for the
prediction claim, so ``neural_at_lag`` reports causality rather than silently
picking a side.
"""

from __future__ import annotations

import numpy as np

from . import config
from .data import AnalysisFrame, Session


def lag_is_causal(k_frames: int) -> bool:
    """True if a column at frame shift ``k`` ends before the target bin."""
    return k_frames >= config.MIN_CAUSAL_LAG_FRAMES


def lag_span_seconds(k_frames: int, dt: float = config.FRAME_DT_NOMINAL) -> tuple[float, float]:
    """Temporal support of the neural column at frame shift ``k``, relative to
    the target bin centre.  Negative is past, positive is future."""
    centre = -dt * k_frames
    return centre - config.SC100_HALF_WIDTH, centre + config.SC100_HALF_WIDTH


def neural_at_lag(
    session: Session, frame_idx: np.ndarray, k_frames: int
) -> np.ndarray:
    """Population spike counts ``k`` frames before each analysis bin.

    Returns ``(n_bins, n_cells)``.  Raises if the shift would index off the
    front of the recording -- ``build_analysis_frame`` already trims the grid so
    this should never fire, and if it does the grid is wrong.
    """
    idx = np.asarray(frame_idx, dtype=int) - int(k_frames)
    if idx.min() < 0 or idx.max() >= session.n_frames:
        raise IndexError(
            f"lag {k_frames} frames runs off the recording "
            f"(frame range {idx.min()}..{idx.max()}, n_frames={session.n_frames})"
        )
    return session.sc100[:, idx].T


def neural_design(
    session: Session,
    frame_idx: np.ndarray,
    lags: tuple[int, ...] = config.NEURAL_LAGS_FRAMES,
    cell_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Stack several lags into one design matrix.

    The core model uses ``lags = (0, 3, 6, 9, 12)`` -- current plus the four
    previous 100 ms windows, spaced 3 frames apart so no two columns of the
    design share a spike.  The causal refit uses ``(2, 5, 8, 11)``.

    ``cell_mask`` selects a subset of cells, which is how the region analysis
    builds its region-only and drop-region designs.

    Returns ``(X, names)`` with ``X`` of shape ``(n_bins, n_cells * n_lags)``.
    """
    blocks, names = [], []
    for k in lags:
        block = neural_at_lag(session, frame_idx, k)
        if cell_mask is not None:
            block = block[:, np.asarray(cell_mask, dtype=bool)]
        blocks.append(block)
        cells = np.flatnonzero(cell_mask) if cell_mask is not None else np.arange(
            session.n_cells
        )
        names.extend(f"cell{c}_lag{k}" for c in cells)
    return np.hstack(blocks), names


def vocal_history(
    frame: AnalysisFrame, n_bins: int = config.VOCAL_HISTORY_BINS
) -> tuple[np.ndarray, list[str]]:
    """Vocalization-onset counts in the preceding ``n_bins`` bins.

    Bin ``t`` itself is **excluded** -- including it would hand the model the
    answer.  Bins before the start of the grid are filled with 0, which is the
    honest value: no observed onset.
    """
    counts = np.asarray(frame.n_voc, dtype=np.float64)
    blocks, names = [], []
    for shift in range(1, n_bins + 1):
        shifted = np.zeros_like(counts)
        shifted[shift:] = counts[:-shift]
        blocks.append(shifted)
        names.append(f"voc_hist_t-{shift}")
    return np.column_stack(blocks), names


def time_features(frame: AnalysisFrame, n_basis: int = 5) -> tuple[np.ndarray, list[str]]:
    """Raised-cosine basis over elapsed time since the start of the encounter.

    This is the "time-only" baseline.  Because the grid is already restricted to
    the encounter, it can only capture slow drift *within* the interaction -- it
    can no longer win by detecting whether the stimulus mouse is present at all.
    """
    t = np.asarray(frame.t_bin, dtype=np.float64)
    elapsed = t - t[0]
    span = elapsed[-1] if elapsed[-1] > 0 else 1.0
    u = elapsed / span

    centres = np.linspace(0.0, 1.0, n_basis)
    width = 1.0 / max(n_basis - 1, 1)
    blocks, names = [], []
    for i, centre in enumerate(centres):
        d = np.clip((u - centre) / width, -1.0, 1.0)
        blocks.append(0.5 * (1.0 + np.cos(np.pi * d)))
        names.append(f"time_basis{i}")
    return np.column_stack(blocks), names


# --------------------------------------------------------------------------
# optional behaviour control (built only if the ladder lands early)
# --------------------------------------------------------------------------


def _bodypart_xy(session: Session, part: str, subject: bool) -> np.ndarray:
    """(n_frames, 2) coordinates of one body part, NaN where poorly tracked."""
    names = [str(n) for n in np.asarray(session.dlc_names).ravel()]
    lo, hi = (0, config.STIM_DLC_COL_START) if subject else (
        config.STIM_DLC_COL_START,
        len(names),
    )
    try:
        xi = next(i for i in range(lo, hi) if names[i] == f"{part}_x")
        yi = next(i for i in range(lo, hi) if names[i] == f"{part}_y")
        li = next(i for i in range(lo, hi) if names[i] == f"{part}_likelihood")
    except StopIteration as exc:
        raise KeyError(f"body part {part!r} not found in dlcData.names") from exc

    xy = session.dlc_X[:, [xi, yi]].copy()
    xy[session.dlc_X[:, li] <= config.DLC_LIKELIHOOD_THRESHOLD] = np.nan
    return xy


def behavior_features(
    session: Session, frame: AnalysisFrame, part: str = "Centre"
) -> tuple[np.ndarray, list[str]]:
    """Subject speed and inter-mouse distance at each analysis bin.

    The optional movement/arousal control: if the neural decoder only tracks the
    animal moving around, this baseline should match it.
    """
    subject = _bodypart_xy(session, part, subject=True)
    stimulus = _bodypart_xy(session, part, subject=False)

    step = np.full(subject.shape[0], np.nan)
    step[1:] = np.linalg.norm(np.diff(subject, axis=0), axis=1)
    speed = step / session.dt
    distance = np.linalg.norm(subject - stimulus, axis=1)

    idx = np.asarray(frame.frame_idx, dtype=int)
    columns = np.column_stack([speed[idx], distance[idx]])
    # DLC dropouts leave NaNs; carry the session median so the design stays finite.
    for j in range(columns.shape[1]):
        col = columns[:, j]
        if np.isnan(col).all():
            col[:] = 0.0
        else:
            col[np.isnan(col)] = np.nanmedian(col)
    return columns, [f"{part}_speed", f"{part}_intermouse_distance"]
