"""Session loading, encounter-window detection, binning and labels.

This module is the frozen contract the rest of the analysis codes against:

    load_session(name)                     -> Session
    build_analysis_frame(session, ...)     -> AnalysisFrame

Design rules that must not be quietly broken:

* **No data patching.**  A session with a missing or empty required field is
  excluded, never defaulted or repaired.  ``load_session`` raises
  ``SessionUnusable``; ``scripts/00_inventory.py`` catches it and records why.
* **Analysis is restricted to the encounter window.**  Vocalizations only occur
  while the stimulus mouse is present (~300-600 s of a ~900 s session), so a
  whole-session model would let a time-only baseline win by learning "is the
  stimulus in the cage".  The window is derived from the stimulus mouse's DLC
  columns, never from the audio, so it stays non-circular.
* **Bins do not overlap.**  ``spikeCounts100ms`` columns are a centered 3-frame
  sliding sum sampled at 30 Hz, so consecutive columns share 2/3 of their
  spikes.  We keep every 3rd frame.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio

from . import config


class SessionUnusable(Exception):
    """Raised when a session fails a hard inclusion criterion.

    Callers record the reason and move on.  Never caught-and-patched.
    """


# --------------------------------------------------------------------------
# containers
# --------------------------------------------------------------------------


@dataclass
class Session:
    """One recording session, loaded verbatim from its ``.mat`` file."""

    name: str
    path: Path
    mouse: str
    stim: str
    index: int
    vocnum: int
    voc_sync_time: float

    t: np.ndarray  # (n_frames,)   DLC frame times, seconds
    sc100: np.ndarray  # (n_cells, n_frames)  centered 100 ms spike counts
    sc33: np.ndarray  # (n_cells, n_frames)  centered 33 ms spike counts
    voc_onsets: np.ndarray  # (n_voc,)  vocalization onset times, seconds

    areas: np.ndarray  # (n_cells,) raw brain-area labels
    area_group: np.ndarray  # (n_cells,) layer-merged labels
    depth: np.ndarray  # (n_cells,)

    dlc_X: np.ndarray  # (n_frames, 48)
    dlc_names: np.ndarray  # (48,)

    encounter: tuple[int, int]  # [start, stop) frame indices of the encounter

    @property
    def n_cells(self) -> int:
        return self.sc100.shape[0]

    @property
    def n_frames(self) -> int:
        return self.sc100.shape[1]

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.t)))

    @property
    def encounter_seconds(self) -> tuple[float, float]:
        a, b = self.encounter
        return float(self.t[a]), float(self.t[b - 1])


@dataclass
class AnalysisFrame:
    """The decimated, encounter-restricted analysis grid for one session.

    One row is one non-overlapping 100 ms bin -- the unit of analysis.
    """

    session_name: str
    mouse: str
    frame_idx: np.ndarray  # (n_bins,) index into the 30 Hz frame grid
    t_bin: np.ndarray  # (n_bins,) bin center time, seconds
    y: np.ndarray  # (n_bins,) 1 if >=1 vocalization onset in this bin
    y_bout: np.ndarray  # (n_bins,) 1 if a bout onset falls in this bin
    n_voc: np.ndarray  # (n_bins,) number of onsets in this bin
    bin_width: float  # seconds
    meta: dict = field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return self.frame_idx.size

    @property
    def base_rate(self) -> float:
        return float(self.y.mean())


# --------------------------------------------------------------------------
# .mat plumbing
# --------------------------------------------------------------------------


def _require(struct, name: str, session_name: str):
    """Fetch a field, raising SessionUnusable if absent or empty."""
    if not hasattr(struct, name):
        raise SessionUnusable(f"{session_name}: missing field '{name}'")
    value = getattr(struct, name)
    if value is None:
        raise SessionUnusable(f"{session_name}: field '{name}' is None")
    if isinstance(value, np.ndarray) and value.size == 0:
        raise SessionUnusable(f"{session_name}: field '{name}' is empty")
    return value


def group_area(area: str) -> str:
    """Merge cortical layers into a single area label (PL5, PL2/3 -> PL)."""
    area = str(area).strip()
    for prefix, group in config.AREA_GROUP_PREFIXES:
        if area.startswith(prefix):
            return group
    return area


def _parse_name(path: Path) -> tuple[str, str, int]:
    """M7_Female_3.mat -> ('M7', 'Female', 3)."""
    match = re.fullmatch(r"(M\d+)_(Female|Male)_(\d+)", path.stem)
    if match is None:
        raise SessionUnusable(f"{path.stem}: filename does not match Mn_Stim_i")
    return match.group(1), match.group(2), int(match.group(3))


# --------------------------------------------------------------------------
# encounter window
# --------------------------------------------------------------------------


def find_encounter_window(dlc_X: np.ndarray, dlc_names, dt: float) -> tuple[int, int]:
    """Locate the social encounter from the stimulus mouse's DLC tracking.

    The stimulus mouse occupies DLC columns 24:48 and those columns are all-NaN
    while it is out of the arena.  Verified on sessions with zero vocalizations
    (M7_Male_3, M2_Female_3), so this definition never touches the audio and
    cannot make the vocalization analysis circular.

    Returns ``[start, stop)`` frame indices of the longest contiguous run in
    which the stimulus mouse is confidently tracked.
    """
    names = [str(n) for n in np.asarray(dlc_names).ravel()]
    stim_likelihood_cols = [
        i
        for i in range(config.STIM_DLC_COL_START, len(names))
        if names[i].endswith("likelihood")
    ]
    if not stim_likelihood_cols:
        raise SessionUnusable("no stimulus-mouse likelihood columns in dlcData")

    likelihood = dlc_X[:, stim_likelihood_cols]
    n_tracked = np.sum(likelihood > config.DLC_LIKELIHOOD_THRESHOLD, axis=1)
    present = n_tracked >= config.MIN_TRACKED_BODYPARTS

    # Smooth over a 10 s window so brief tracking dropouts do not split the run.
    width = max(1, int(round(config.PRESENCE_SMOOTH_S / dt)))
    kernel = np.ones(width) / width
    smoothed = np.convolve(present.astype(float), kernel, mode="same")
    occupied = smoothed > config.PRESENCE_SMOOTH_FRACTION

    start, stop = _longest_true_run(occupied)
    if stop - start < 1:
        raise SessionUnusable("no contiguous encounter window detected from DLC")
    return start, stop


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """Return [start, stop) of the longest run of True in a boolean array."""
    if not mask.any():
        return 0, 0
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, stops = edges[0::2], edges[1::2]
    longest = int(np.argmax(stops - starts))
    return int(starts[longest]), int(stops[longest])


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def session_paths(data_dir: Path | None = None) -> list[Path]:
    """All 33 session files, sorted by name."""
    data_dir = Path(data_dir) if data_dir is not None else config.DATA_DIR
    return sorted(data_dir.glob("*.mat"))


def load_session(name: str | Path, data_dir: Path | None = None) -> Session:
    """Load one session, or raise ``SessionUnusable`` if it fails any criterion.

    Criteria (plan section "Inclusion criteria"), applied as hard filters:

    1. mouse in ``config.INCLUDE_MICE``
    2. stim in ``config.INCLUDE_STIM``
    3. all required fields present and non-empty
    4. at least ``config.MIN_VOCALIZATIONS`` vocalizations
    5. a contiguous encounter window detectable from the stimulus-mouse DLC
    """
    path = Path(name)
    if path.suffix != ".mat":
        path = path.with_suffix(".mat")
    if not path.is_absolute():
        base = Path(data_dir) if data_dir is not None else config.DATA_DIR
        path = base / path.name
    if not path.exists():
        raise SessionUnusable(f"{path.name}: file not found")

    session_name = path.stem
    mouse, stim, index = _parse_name(path)

    # --- criteria 1 and 2: cheap, check before reading 10 MB off disk -----
    if mouse not in config.INCLUDE_MICE:
        raise SessionUnusable(f"mouse {mouse} not in {config.INCLUDE_MICE}")
    if stim not in config.INCLUDE_STIM:
        raise SessionUnusable(f"stim {stim} not in {config.INCLUDE_STIM}")

    mat = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    if "data" not in mat or "sessionParams" not in mat:
        raise SessionUnusable(f"{session_name}: missing 'data' or 'sessionParams'")
    data, params = mat["data"], mat["sessionParams"]

    # --- criterion 3: required fields present and non-empty ---------------
    sc100 = np.asarray(_require(data, "spikeCounts100ms", session_name), dtype=np.float64)
    sc33 = np.asarray(_require(data, "spikeCounts33ms", session_name), dtype=np.float64)
    voc_onsets = np.asarray(
        _require(data, "vocalizationTimes", session_name), dtype=np.float64
    ).ravel()
    dlc = _require(data, "dlcData", session_name)
    t = np.asarray(_require(dlc, "t", session_name), dtype=np.float64).ravel()
    dlc_X = np.asarray(_require(dlc, "X", session_name), dtype=np.float64)
    dlc_names = np.asarray(_require(dlc, "names", session_name)).ravel()
    cells = _require(data, "cells", session_name)
    areas = np.asarray(
        [str(a) for a in np.atleast_1d(_require(cells, "brainArea", session_name))]
    )
    depth = np.asarray(_require(cells, "depth", session_name), dtype=np.float64).ravel()
    vocnum = int(_require(params, "vocnum", session_name))
    voc_sync_time = float(_require(params, "vocSyncTime", session_name))

    # --- shape agreement --------------------------------------------------
    if sc100.shape != sc33.shape:
        raise SessionUnusable(
            f"{session_name}: sc100 {sc100.shape} != sc33 {sc33.shape}"
        )
    if sc100.shape[1] != t.size:
        raise SessionUnusable(
            f"{session_name}: {sc100.shape[1]} spike bins vs {t.size} DLC frames"
        )
    if dlc_X.shape[0] != t.size:
        raise SessionUnusable(
            f"{session_name}: dlcData.X has {dlc_X.shape[0]} rows vs {t.size} frames"
        )
    if areas.size != sc100.shape[0]:
        raise SessionUnusable(
            f"{session_name}: {areas.size} area labels vs {sc100.shape[0]} cells"
        )

    dt = float(np.median(np.diff(t)))
    if abs(dt - config.FRAME_DT_NOMINAL) > config.FRAME_DT_TOLERANCE:
        raise SessionUnusable(
            f"{session_name}: frame dt {dt * 1000:.1f} ms is off the ~33.2 ms grid"
        )

    # --- criterion 4: enough positives to fit anything --------------------
    if voc_onsets.size < config.MIN_VOCALIZATIONS:
        raise SessionUnusable(
            f"{session_name}: {voc_onsets.size} vocalizations "
            f"< {config.MIN_VOCALIZATIONS}"
        )

    # --- criterion 5: a contiguous encounter window -----------------------
    encounter = find_encounter_window(dlc_X, dlc_names, dt)

    return Session(
        name=session_name,
        path=path,
        mouse=mouse,
        stim=stim,
        index=index,
        vocnum=vocnum,
        voc_sync_time=voc_sync_time,
        t=t,
        sc100=sc100,
        sc33=sc33,
        voc_onsets=voc_onsets,
        areas=areas,
        area_group=np.asarray([group_area(a) for a in areas]),
        depth=depth,
        dlc_X=dlc_X,
        dlc_names=dlc_names,
        encounter=encounter,
    )


def load_included_sessions(data_dir: Path | None = None) -> list[Session]:
    """Every session that passes all five inclusion criteria."""
    sessions = []
    for path in session_paths(data_dir):
        try:
            sessions.append(load_session(path))
        except SessionUnusable:
            continue
    return sessions


# --------------------------------------------------------------------------
# labels and the analysis grid
# --------------------------------------------------------------------------


def bout_onsets(voc_onsets: np.ndarray, gap_s: float = config.BOUT_GAP_S) -> np.ndarray:
    """Onsets that start a new bout: no preceding onset within ``gap_s``."""
    onsets = np.sort(np.asarray(voc_onsets, dtype=np.float64).ravel())
    if onsets.size == 0:
        return onsets
    is_new = np.concatenate(([True], np.diff(onsets) > gap_s))
    return onsets[is_new]


def build_analysis_frame(
    session: Session,
    decimate: int = config.DECIMATE,
    restrict_to_encounter: bool = True,
    bout_gap_s: float = config.BOUT_GAP_S,
) -> AnalysisFrame:
    """Decimate to non-overlapping 100 ms bins and attach labels.

    ``decimate=3`` keeps every 3rd frame, so no two bins share a spike -- each
    ``spikeCounts100ms`` column spans 3 frames.

    The grid starts far enough into the session that the largest neural lag is
    still in range, so no model ever indexes off the front of the recording.
    """
    if restrict_to_encounter:
        lo, hi = session.encounter
    else:
        lo, hi = 0, session.n_frames

    # Leave room for the longest lag any model will request, and for the
    # centered 100 ms column at the far end.
    max_lag = max(config.NEURAL_LAGS_FRAMES + config.NEURAL_LAGS_CAUSAL_FRAMES)
    lo = max(lo, max_lag + 1)
    hi = min(hi, session.n_frames - 1)
    if hi - lo < decimate * config.N_FOLDS:
        raise SessionUnusable(
            f"{session.name}: encounter window too short after trimming "
            f"({hi - lo} frames)"
        )

    frame_idx = np.arange(lo, hi, decimate, dtype=int)
    t_bin = session.t[frame_idx]
    bin_width = decimate * session.dt

    # Bin edges are centered on each retained frame so that bin i covers exactly
    # the span of spikeCounts100ms[:, i].
    edges = np.concatenate((t_bin - bin_width / 2.0, [t_bin[-1] + bin_width / 2.0]))

    n_voc, _ = np.histogram(session.voc_onsets, bins=edges)
    n_bout, _ = np.histogram(bout_onsets(session.voc_onsets, bout_gap_s), bins=edges)

    return AnalysisFrame(
        session_name=session.name,
        mouse=session.mouse,
        frame_idx=frame_idx,
        t_bin=t_bin,
        y=(n_voc > 0).astype(int),
        y_bout=(n_bout > 0).astype(int),
        n_voc=n_voc.astype(int),
        bin_width=bin_width,
        meta={
            "stim": session.stim,
            "index": session.index,
            "n_cells": session.n_cells,
            "n_vocalizations": int(session.voc_onsets.size),
            "encounter_s": session.encounter_seconds,
            "session_duration_s": float(session.t[-1] - session.t[0]),
            "dt": session.dt,
            "decimate": decimate,
            "bout_gap_s": bout_gap_s,
            "voc_sync_time": session.voc_sync_time,
        },
    )
