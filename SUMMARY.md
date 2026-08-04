# What was done (part 1 of 3 — Amit's part)

Branch: `decoding-analysis`. `main` is untouched and still matches the remote.

## Built

| file | what it does |
|---|---|
| `src/ndsproj/config.py` | all shared constants (lags, bins, inclusion criteria, seed) |
| `src/ndsproj/data.py` | `load_session`, encounter window, 100 ms binning, labels |
| `src/ndsproj/features.py` | `neural_at_lag`, vocal history, time basis, behaviour |
| `src/ndsproj/splits.py` | blocked CV with a gap + per-fold positive report |
| `src/ndsproj/figures.py` | shared plotting style |
| `scripts/00_inventory.py` | screens all 33 sessions → `results/session_inventory.csv` |
| `scripts/01_sanity.py` | Figure 1 → `figures/fig1_sanity.pdf` |
| `tests/test_contract.py` | 8 verification tests, all passing |
| `README.md`, `.gitignore`, `references.bib` | repo setup |

Parts 2 (models) and 3 (regions, bouts) are **not** built — they code against the
frozen contract listed in `README.md`.

## Verified in the data

1. **`spikeCounts100ms` is centered, not causal.** Column *i* = `sc33[i-1]+sc33[i]+sc33[i+1]`,
   spanning `[t_i−49.8 ms, t_i+49.8 ms)`. Verified against raw `cells.spikes`. A lag
   is causal only from *k* = 2 frames (66.5 ms).
2. **Session structure: 5 min alone → ~5 min encounter → 5 min alone.** The stimulus
   mouse's DLC columns are all-NaN outside the encounter, so the window can be found
   without touching the audio. It contains ≥98% of vocalizations in every session.
3. **Vocalizations occur only inside the encounter** ⇒ all analysis is restricted to
   it, otherwise a time-only baseline wins by detecting the stimulus mouse.
4. **7 usable sessions**, exactly the mice 7 and 8 named in `main.tex`, female-stim only.

## Result that changes expectations

**Single neurons carry almost no information about whether a vocalization is
occurring.** Per-cell AUC (vocal vs non-vocal bins) against a 300-shift circular
null:

| session | max AUC | null p95 | cells above null | population *p* |
|---|---|---|---|---|
| M7_Female_1 | 0.572 | 0.569 | 1 | **0.000** |
| M7_Female_2 | 0.554 | 0.553 | 2 | 0.060 |
| M7_Female_3 | 0.549 | 0.546 | 2 | 0.063 |
| M7_Female_4 | 0.621 | 0.620 | 1 | 0.067 |
| M8_Female_2 | 0.542 | 0.576 | 0 | 0.110 |
| M8_Female_3 | 0.550 | 0.557 | 0 | 0.093 |
| M8_Female_4 | 0.548 | 0.570 | 0 | 0.790 |

Only M7_Female_1 is clearly above chance. A population decoder pools across
~165 cells × 5 lags and can still find distributed signal that no single cell shows,
so this does not doom the project — but expect **modest** PR-AUC, make the
circular-shift null central rather than an afterthought, and treat a negative
result as a real possible outcome (`main.tex` §Negative result already allows it).

## Two things needing a human

- **`references.bib`**: only `Sangiamo2020` is verified. `Inagaki2026` and `Sharif2024`
  are stubs marked `VERIFY` — fill them in before compiling.
- **M7_Female_4**: 3 of its 5 CV folds have <20 positives (11, 10, 13). Either drop it
  or report it separately. Exactly the risk Yael warned about.
- **Ask Shai**: is `vocSyncTime` already applied to `vocalizationTimes`? Assumed yes.
