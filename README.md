# Decoding vocalizations from neural activity

Neural Data Science (00970405), project 4.
Amit Heshes, Kesem Shapira, Jonathan Keselman.

**Question.** Does the current and preceding population state tell us whether a
mouse is vocalizing now, and which recorded brain region carries most of that
information?

The full plan, including the three-way split of the work, is in
[plans/project_plan.md](plans/project_plan.md).

## Setup

Python only -- no MATLAB needed. Anaconda has everything:

```
C:\Users\amith\anaconda3\python.exe
```

Requires numpy, scipy, scikit-learn, matplotlib. `first_week.m` is kept as the
week-1 data exploration artifact and is not part of the pipeline.

## Running

```bash
python tests/test_contract.py   # verify the data contract first
python scripts/00_inventory.py  # -> results/session_inventory.csv
python scripts/01_sanity.py     # -> figures/fig1_sanity.pdf, results/fold_report.csv
```

`results/` and `figures/` are gitignored; regenerate them with the scripts.

## Layout

Each module has exactly one owner, so the three parts do not collide.

| module | owner | contents |
|---|---|---|
| `src/ndsproj/config.py` | 1 | constants shared by everything |
| `src/ndsproj/data.py` | 1 | loading, encounter window, binning, labels |
| `src/ndsproj/features.py` | 1 | neural lags, vocal history, time, behaviour |
| `src/ndsproj/splits.py` | 1 | blocked CV with a gap |
| `src/ndsproj/models.py` | 2 | the four-model ladder |
| `src/ndsproj/evaluate.py` | 2 | PR-AUC / log loss, circular-shift null |
| `src/ndsproj/regions.py` | 3 | region grouping, matched subsampling |
| `src/ndsproj/bouts.py` | 3 | bout-onset labels, silent-bin restriction |
| `src/ndsproj/figures.py` | shared | plotting style |

## The contract

Parts 2 and 3 code against these five signatures and nothing else:

```python
load_session(name)                     -> Session
build_analysis_frame(session, ...)     -> AnalysisFrame
neural_at_lag(session, frame_idx, k)   -> (n_bins, n_cells)
blocked_cv(frame, ...)                 -> [Fold, ...]
fold_positive_report(frame, folds)     -> [dict, ...]
```

## Three things that are easy to get wrong

1. **`spikeCounts100ms` is not causal.** Column *i* is a *centered* 3-frame sum
   of `spikeCounts33ms`, spanning `[t_i - 49.8 ms, t_i + 49.8 ms)`. It includes
   ~50 ms of future spikes. Fine for decoding; fatal for a prediction claim.
   A lag is causal only from `k = 2` frames (66.5 ms) onward.

2. **Analysis is restricted to the encounter window.** Vocalizations occur only
   while the stimulus mouse is present (~300-600 s of a ~900 s session). On the
   whole session a time-only baseline would win by learning "is the stimulus in
   the cage". The window comes from the stimulus mouse's DLC columns, never from
   the audio, so it stays non-circular.

3. **Consecutive `sc100` columns share 2/3 of their spikes.** The grid keeps
   every 3rd frame so that analysis bins do not overlap.

## Sessions

7 of 33 sessions are used: `M7_Female_1..4` and `M8_Female_2..4`. Every other
session fails a hard inclusion criterion -- wrong mouse, male stimulus (nearly
silent), or too few vocalizations. Sessions are never patched; a missing field
excludes the session. See `results/session_inventory.csv` for the full table.
