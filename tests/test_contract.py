"""Verification tests for the data contract.

These cover items 2-4 of the plan's verification section.  Run them before
trusting any downstream result -- in particular ``test_lag_indexing``, which is
what makes the secondary causal claim believable.

    python tests/test_contract.py          # standalone
    pytest tests/test_contract.py          # or under pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ndsproj import config  # noqa: E402
from ndsproj.data import (  # noqa: E402
    build_analysis_frame,
    find_encounter_window,
    load_included_sessions,
    load_session,
)
from ndsproj.features import lag_is_causal, lag_span_seconds, neural_at_lag  # noqa: E402

EXPECTED_SESSIONS = {
    "M7_Female_1",
    "M7_Female_2",
    "M7_Female_3",
    "M7_Female_4",
    "M8_Female_2",
    "M8_Female_3",
    "M8_Female_4",
}


def test_included_set_is_exactly_the_seven():
    """Verification #1: the inclusion criteria reproduce the planned session set."""
    names = {s.name for s in load_included_sessions()}
    assert names == EXPECTED_SESSIONS, f"got {sorted(names)}"


def test_sc100_is_centered_three_frame_sum():
    """spikeCounts100ms[:, i] == sc33[:, i-1] + sc33[:, i] + sc33[:, i+1].

    The whole causality argument rests on this, so assert it rather than trust
    the documentation.
    """
    session = load_session("M7_Female_3")
    total = np.zeros_like(session.sc33)
    for k in (-1, 0, 1):
        total += np.roll(session.sc33, -k, axis=1)
    inner = slice(3, session.n_frames - 3)
    match = (total[:, inner] == session.sc100[:, inner]).mean()
    assert match > 0.99, f"only {match:.4f} of entries match the centered-sum model"


def test_lag_indexing_and_causality():
    """Verification #3: a lag is causal exactly when k >= 2.

    At k frames the column spans [t - dt*k - 49.8ms, t - dt*k + 49.8ms).  It
    ends before the target bin only once dt*k exceeds the 49.8 ms half-width,
    i.e. from k = 2 (66.5 ms) onward.
    """
    for k in range(0, 6):
        start, end = lag_span_seconds(k)
        assert start < end
        assert lag_is_causal(k) == (end <= 0), f"k={k}: span ends at {end * 1000:.1f} ms"

    assert not lag_is_causal(0) and not lag_is_causal(1)
    assert lag_is_causal(2)
    assert all(lag_is_causal(k) for k in config.NEURAL_LAGS_CAUSAL_FRAMES)

    # And the array actually shifts: the lagged design must equal sc100 read at
    # frame_idx - k, never at frame_idx.
    session = load_session("M7_Female_3")
    frame = build_analysis_frame(session)
    for k in (0, 2, 5, 12):
        got = neural_at_lag(session, frame.frame_idx, k)
        want = session.sc100[:, frame.frame_idx - k].T
        assert np.array_equal(got, want), f"lag {k} does not index frame_idx - k"

    # Verification #7: a causal and an anti-causal lag must differ.
    past = neural_at_lag(session, frame.frame_idx, 5)
    future = neural_at_lag(session, frame.frame_idx, -5)
    assert not np.array_equal(past, future)


def test_bins_do_not_overlap():
    """Verification #4: consecutive analysis bins share no spikes.

    sc100 columns span 3 frames, so retained frames must be at least 3 apart.
    """
    session = load_session("M7_Female_3")
    frame = build_analysis_frame(session)
    gaps = np.diff(frame.frame_idx)
    assert gaps.min() >= config.SC100_SPAN_FRAMES, f"minimum gap is {gaps.min()} frames"


def test_grid_never_runs_off_the_recording():
    """The largest lag any model uses must stay inside the recording."""
    session = load_session("M7_Female_3")
    frame = build_analysis_frame(session)
    max_lag = max(config.NEURAL_LAGS_FRAMES + config.NEURAL_LAGS_CAUSAL_FRAMES)
    assert frame.frame_idx.min() - max_lag >= 0
    assert frame.frame_idx.max() < session.n_frames


def test_encounter_window_is_independent_of_audio():
    """Verification #2: the window is detectable in silent sessions too.

    M7_Male_3 and M2_Female_3 have zero vocalizations, so recovering a sensible
    window there proves the definition never touches the audio.
    """
    import scipy.io as sio

    for name in ("M7_Male_3", "M2_Female_3"):
        mat = sio.loadmat(
            str(config.DATA_DIR / f"{name}.mat"), squeeze_me=True, struct_as_record=False
        )
        dlc = mat["data"].dlcData
        t = np.asarray(dlc.t, dtype=float).ravel()
        dt = float(np.median(np.diff(t)))
        lo, hi = find_encounter_window(
            np.asarray(dlc.X, dtype=float), np.asarray(dlc.names).ravel(), dt
        )
        assert np.asarray(mat["data"].vocalizationTimes).size == 0, f"{name} has audio"
        start, end = t[lo], t[hi - 1]
        assert 200 < start < 400, f"{name}: window starts at {start:.0f}s"
        assert 500 < end < 700, f"{name}: window ends at {end:.0f}s"


def test_encounter_window_contains_the_vocalizations():
    """The DLC-derived window never sees the audio, so this is an honest check."""
    for session in load_included_sessions():
        start, end = session.encounter_seconds
        outside = np.mean(
            (session.voc_onsets < start) | (session.voc_onsets > end)
        )
        assert outside < 0.05, f"{session.name}: {100 * outside:.1f}% of calls outside"


def test_vocal_history_excludes_the_current_bin():
    """Handing the model the current bin's audio would leak the answer."""
    from ndsproj.features import vocal_history

    session = load_session("M7_Female_3")
    frame = build_analysis_frame(session)
    history, names = vocal_history(frame)
    assert history.shape == (frame.n_bins, config.VOCAL_HISTORY_BINS)
    assert all("t-" in n for n in names)
    # Shifting by one bin means row i must equal the count at row i-1.
    assert np.array_equal(history[1:, 0], frame.n_voc[:-1])
    assert history[0, 0] == 0


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as exc:
            print(f"FAIL  {test.__name__}\n        {exc}")
            failures += 1
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR {test.__name__}\n        {type(exc).__name__}: {exc}")
            failures += 1
        else:
            print(f"pass  {test.__name__}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
