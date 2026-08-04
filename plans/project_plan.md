# Project 4 — Decoding Vocalizations from Neural Activity: Verified Plan & 3-Way Split

**Team:** Amit Heshes, Kesem Shapira, Jonathan Keselman
**Deadline:** end of August 2026 (per Yael's email; the course PDF's "Aug 8" is superseded) — but the team intends to finish in a few days, so this plan is ordered by dependency, not by date.
**Language:** Python (Anaconda `C:\Users\amith\anaconda3\python.exe` — MATLAB is not installed on this machine)
**Runtime:** not a constraint. Every resampling parameter is set at full strength.

---

## Context

[main.tex](main.tex) is the project characterization report for Project 4 ("Can we decode vocalizations from neural activity? Which brain area matters most?"). It was written before the data was inspected. I loaded all 33 `.mat` files and verified the plan against them. **The core question is sound and feasible**, but seven claims in `main.tex` are wrong, under-specified, or framed as prediction when the project is a decoding project — in ways that would invalidate the results. Yael's email adds two further requirements. This plan corrects the design, then splits the work three ways.

---

## Goal, methods, steps (the concise reminder you asked for)

**Goal — this is a DECODING project.** Test whether the **current and preceding** population state tells us whether a vocalization is occurring **now**, and which recorded brain region carries most of that information. The strictly-causal (predictive) variant is a *secondary* claim, not the headline.

**Method.** Per session, restricted to the social-encounter window: decode a binary per-bin label "a vocalization onset occurs in this 100 ms bin" from the **current plus preceding** population spike-count vectors, using L2-regularized logistic regression under blocked cross-validation. Compare against the four-way ladder Yael specified; then run a lag sweep that also delivers the causal/predictive variant.

**Steps.** (1) Build the data layer and freeze a contract → (2) sanity-check the labels and folds → (3) run the four-model ladder → (4) sweep the lag (prediction variant) → (5) region analysis + bout onset → (6) write up.

### The claim hierarchy (state it this way in the report)

| | claim | neural input | note |
|---|---|---|---|
| **Primary — decoding** | "Population activity around time *t* carries information about whether a vocalization occurs at time *t*." | current + previous: τ ∈ {0, 3, 6, 9, 12} frames = 0/100/200/300/400 ms | τ = 0 is a *centered* ±49.8 ms window. That is **legitimate here** — no causal claim rests on it. It must simply be *stated*, not fixed. |
| Extension | + vocal history | same, ⊕ voc-onset counts in preceding *L* bins | does audio history add over neural? (This is Yael's 4th input type.) |
| **Secondary — prediction** | "…and it does so *before* the vocalization." | same models re-fit with **causal lags only**, τ ≥ 2 frames (66.5 ms) | This is where the centered window matters, and it is what answers Yael's question. |

---

## What the data actually is (all verified, not assumed)

| Fact | Evidence |
|---|---|
| **`spikeCounts33ms[:,i]` is *centered* on frame time `t_i`**, covering `[t_i−16.6 ms, t_i+16.6 ms)` | Re-binned raw `cells.spikes` against three edge conventions: centered = 99.87% exact match, left/right = ~88% |
| **`spikeCounts100ms[:,i] = sc33[:,i−1]+sc33[:,i]+sc33[:,i+1]`**, i.e. a **centered** 100 ms window covering `[t_i−49.8 ms, t_i+49.8 ms)` | 99.35% exact match over all cells × bins |
| ⇒ It **leaks 49.8 ms of future**, and consecutive columns share 2/3 of their spikes | follows from the above |
| Grid is **30.09 Hz** (27,281 columns, `dt` = 33.23 ms) — *not* 10 Hz | `median(diff(dlcData.t))` |
| **Session structure: 5 min alone → ~5 min encounter (≈300–600 s) → 5 min alone.** Stimulus-mouse DLC columns are all-NaN outside the encounter | verified in 4 sessions *including two with zero vocalizations* → structural, non-circular |
| **Vocalizations occur only inside the encounter window**, in every session | voc range vs DLC-derived window match to within ~5 s |
| `vocalizationTimes` are **onset times only** (1-D, no durations); min inter-onset interval = exactly 1 frame | shape `(n_voc,)`, `min(diff)` = 0.0333 s |
| `sessionParams.vocSyncTime` exists (0–7.1 s) — an audio sync offset of unclear application | appears already applied for M7/M8; **M2_Female_1 has 7% of vocs past the end of the video** |

### Usable sessions — 7, all female-stim

| session | n_voc | n_cells | pos. rate *in encounter* | bout onsets (gap>0.5 s) |
|---|---|---|---|---|
| M7_Female_3 | 1125 | 163 | 34.5% | 129 |
| M7_Female_2 | 941 | 177 | 28.1% | 115 |
| M7_Female_1 | 779 | 166 | 25.1% | 110 |
| M8_Female_2 | 370 | 130 | 12.0% | 87 |
| M8_Female_3 | 362 | 98 | 11.5% | 121 |
| M8_Female_4 | 211 | 139 | 6.7% | 65 |
| M7_Female_4 | 134 | 212 | 4.6% | 57 |

This is **exactly the set `main.tex` §Data inquiry already specifies** — mice 7 and 8 — narrowed to the female-stim sessions, which is where all the vocalizations are. The only refinement the data forces is dropping M7's three male-stim sessions (41, 7 and 0 vocalizations).

Everything else is unusable: **male-stim sessions are essentially silent** (≤41 vocalizations, most are 0), M6_Female_1 has 32, M2/M3 max out at 14. Encounter window ≈ 3,000 non-overlapping 100 ms bins per session.

**Inclusion criteria — apply as hard filters, exclude anything that fails; never repair a session.**
1. `sessionParams.mouse` ∈ {M7, M8} *(as registered in `main.tex`)*
2. `sessionParams.stim` == `Female`
3. All required fields present and non-empty: `spikeCounts100ms`, `vocalizationTimes`, `dlcData.t`, `dlcData.X`, `cells.brainArea`, `sessionParams.vocnum`, `sessionParams.vocSyncTime`
4. `len(vocalizationTimes) ≥ 100` — enough positives for a supervised fit under blocked CV
5. A single contiguous encounter window is detectable from the stimulus-mouse DLC columns

All 7 sessions above pass all five. `00_inventory.py` writes the pass/fail reason for **all 33** sessions to `results/session_inventory.csv` — that table is the reproducibility artifact and goes in the report.

### Regions available (grouped; layers merged)

- **M7 = medial prefrontal:** PL ≈ 65, ACA ≈ 60, ILA ≈ 20, MOs ≈ 15 per session
- **M8 = subcortical/septal:** LS ≈ 30, DP ≈ 25, TTd ≈ 20, PL ≈ 20, STR ≈ 15, ILA ≈ 15, MS ≈ 5

The two mice share almost no regions ⇒ region comparison is **per-mouse only**, exactly as `main.tex` says.

---

## Corrections to `main.tex` (must be made — these are report edits, not just code)

1. **Session selection — the choice of mice 7 and 8 is confirmed; only the numbers and the stim filter need fixing.** "average of above 20" → actual means are **432 (M7)** and **118 (M8)**. And the usable set is **female-stim sessions only** (7 of them), not "interactions between male and female" in general — the male-stim sessions of M7 and M8 produce almost no vocalizations (41, 7, 0 and 0, 1, 0, 2).
2. **Restrict all modelling to the encounter window.** Since vocalizations occur *only* while the stimulus mouse is present, a whole-session model — and especially the "time-only" baseline — would score near-perfectly by learning *"is the stimulus present"*. This is a fatal confound as currently written. Define the window from stimulus-mouse DLC NaN structure (non-circular; does not use audio).
3. **Decimate to non-overlapping bins.** Take every 3rd column of `spikeCounts100ms`; consecutive columns otherwise share 2/3 of their spikes and inflate effective sample size ~3×.
4. **Drop the count-based target.** `main.tex` §Mathematical formulation mixes "binary `y_t`" with "probability … estimated via the number of vocalizations in the window". Keep the binary formulation only.
5. **Replace `Δ` (prediction horizon) with the lag sweep.** Fix the target as "voc onset in bin *t*" and sweep the neural lag τ. These are equivalent, and one parameter is clearer than two. The four input types in `main.tex` §Features stay exactly as written — they are already correct.
6. **Re-word the framing from prediction to decoding.** `main.tex` §Biological motivation currently reads *"whether neural activity in the medial prefrontal cortex can **predict upcoming** social vocalizations"*, and §Mathematical formulation defines `y_t = 1` if a vocalization occurs in `[t, t+Δ]` — both are *prediction* framings. The project question (course PDF #4) and our chosen claim are **decoding**. Rewrite the motivation around "how social communication is *represented* in population activity", set the core target to the concurrent bin, and present the causal/predictive result as the secondary claim (M5 + shaded region of Figure 3).
7. **Add `references.bib`** — it does not exist, so `main.tex` currently will not build a bibliography. Keys needed: `Inagaki2026`, `Sangiamo2020`, `Sharif2024`.

## Yael's two requirements — how they are met

- **"Define prediction vs decoding"** → answered by the claim hierarchy above plus the **lag sweep** (Figure 3). We state plainly: *this is a decoding project*; the headline number is the concurrent decoder at τ = 0, whose 100 ms window is centered and therefore spans ±49.8 ms around the bin — disclosed, not hidden, because no causal claim rests on it. The lag sweep then extends the same model across τ ∈ [−500, +1000] ms and shades the causally-valid region (τ ≥ +66.5 ms); the PR-AUC surviving inside that region is the *prediction* result, reported as secondary. So the definition is explicit **and** empirical.
- **"Sanity-check vocalization rate over time; confirm enough positives per block"** → Figure 1 panels (a) and (b), owned by Person 1, produced **before** any modelling.

---

## Design decisions

**Unit of analysis.** One non-overlapping 100 ms bin inside the encounter window (~3,000/session).

**Target.** `y_t = 1` if ≥1 vocalization onset falls in bin *t*.

**Neural features.** `sc100[:, frame_idx − k]` for integer frame shifts *k* (33.23 ms steps) — using the provided matrix as decided, not re-binned raw spikes. The neural input is **current + previous**: `k ∈ {0, 3, 6, 9, 12}` = 0/100/200/300/400 ms, spaced 3 frames apart so the windows do not overlap. *L* = 4 previous windows, matching `main.tex` §Features.

**Model ladder — exactly the four input types from Yael's email and `main.tex` §Features**, plus M0 as the trivial base-rate reference. All L2-regularized logistic regression; `C` chosen on an inner validation split.

| | `main.tex` name | Yael's name | inputs |
|---|---|---|---|
| M0 | — | — | intercept only (train base rate — the trivial reference) |
| M1 | baseline 1 | time-only | spline basis on elapsed time *since encounter onset* |
| M2 | baseline 2 | vocal-history-only | voc-onset counts in preceding *L* bins, **excluding bin *t*** |
| **M3** | **model 1** | **neural-only — CORE** | **spike counts at τ ∈ {0, 3, 6, 9, 12}** (current + previous) |
| M4 | model 2 | neural + vocal-history | M3 ⊕ M2 |

M3 vs M0/M1/M2 answers *"is there neural information at all, beyond time and audio history?"* — that is the core result. M4 answers *"does vocal history add on top?"*

**Two variants of the same ladder** (not extra rungs — the identical models re-fit):
- **Causal / predictive variant.** Refit M3 and M4 with `k ∈ {2, 5, 8, 11}` only (all windows end before bin *t*). This is the secondary claim and Yael's prediction-vs-decoding answer.
- **Behaviour control (optional).** An M1-style baseline using DLC speed + inter-mouse distance, to rule out movement/arousal. Build only if the ladder lands early.

**Metrics.** PR-AUC (primary) and log loss — both explicitly requested by Yael. Plus ROC-AUC and PR-AUC ÷ base rate (base rate varies 4.6–34.5% across sessions, so raw PR-AUC is not comparable between sessions).

**Validation.** Blocked CV in time inside the encounter window: 5 contiguous folds of ~60 s, with a gap of at least `max(lag) + L` bins between train and test. **Pool out-of-fold predictions before computing PR-AUC** rather than averaging per-fold PR-AUC — far more stable when some folds have few positives. Report per-fold positive counts and flag any fold with <20 positives.

**Null model.** **Circular shift** of the neural matrix relative to the labels within the encounter window (preserves both neural and label autocorrelation). Plain label shuffling destroys autocorrelation and gives an anti-conservative null — use it only as a secondary reference. **1000 shifts** → empirical *p*.

**Claim level.** **Within-session only** — every result is per session, reported across the 7 sessions. Leave-one-session-out generalization within a mouse is an optional extension, not part of the deliverable. Never across mice (disjoint regions).

---

## Repository layout

One module per concern, and **each module has exactly one owner** — that is what makes the three-way split work without merge conflicts.

```
data/                        # 33 .mat, already committed
src/ndsproj/
  data.py        # P1  load_session, encounter window, bin grid, labels
  features.py    # P1  neural_at_lag, vocal_history, time_features
  splits.py      # P1  blocked_cv, fold_positive_report
  models.py      # P2  the M0-M5 ladder
  evaluate.py    # P2  PR-AUC / log loss / ROC-AUC, circular-shift null
  regions.py     # P3  grouping map, matched subsampling, region families
  bouts.py       # P3  bout-onset labels, silent-bin restriction
  figures.py     # shared plotting helpers (agree the style once, up front)
scripts/
  00_inventory.py   01_sanity.py   02_ladder.py
  03_lag_sweep.py   04_regions.py  05_bouts.py
results/  figures/           # gitignored except summary csv/json
main.tex  references.bib  .gitignore
```

### The frozen contract (Person 1 delivers this first; 2 and 3 code against it)

```python
load_session(name) -> Session
# .t (n_frames,)  .sc100 (n_cells,n_frames)  .sc33  .voc_onsets (n_voc,)
# .areas .area_group .depth (n_cells,)  .dlc_X (n_frames,48) .dlc_names
# .mouse .stim .index .voc_sync_time

build_analysis_frame(session, bin_ms=100, decimate=3) -> AnalysisFrame
# .frame_idx (n_bins,) int -> index into the 30 Hz grid
# .t_bin  .in_encounter (bool)  .y (int)  .y_bout (int)  .n_voc (int)

neural_at_lag(session, frame_idx, k_frames) -> (n_bins, n_cells)
blocked_cv(frame, n_folds=5, gap_bins=..., min_pos=20) -> [(train, val, test), ...]
```

Until it is frozen, Persons 2 and 3 develop against a synthetic `AnalysisFrame` with the same fields. Once frozen, these five signatures do not change — if one must, it is announced to both others before the edit.

---

## The three-way split (by pipeline layer)

### Person 1 — **Amit**: data & validation layer, sanity checks
*Owns the contract everyone else depends on, so this is front-loaded. Freeze it before doing anything else, including the figures.*

- `data.py` — `load_session` + `Session` dataclass; encounter window; decimated bin grid; labels.
  - **No data patching.** If a required field is missing or empty, the session is *excluded*, never defaulted, imputed, or repaired. `load_session` raises; `00_inventory.py` catches, records the reason, and moves on. (This only affects sessions outside the included set anyway — e.g. M2_Female_4 and M3_Male_2 have empty `vocnum`/`vocSyncTime`, and both are already excluded on mouse and vocalization-count grounds.)
  - Encounter window from the stimulus-mouse DLC NaN structure: `present = (# of the 8 stim-mouse likelihood columns > 0.9) ≥ 4`, smoothed with a 10 s median, take the largest contiguous run. Validate it recovers ≈300–600 s in all 7 sessions.
  - Labels: `y`, `n_voc`, `y_bout` (bout onset = a voc onset with no preceding onset within *G*; *G* = 0.5 s primary, 1 s sensitivity).
- `features.py` — `neural_at_lag`, `vocal_history`, `time_features`; plus `behavior_features` (speed of `Centre_x/y`, inter-mouse distance between the two `Centre` points, gated on likelihood) **only if M2b is built**.
- `splits.py` — `blocked_cv` with gap, plus `fold_positive_report()`.
- `scripts/00_inventory.py` → `results/session_inventory.csv`: every one of the 33 sessions with its pass/fail against the five inclusion criteria and the reason for exclusion. The reproducibility artifact, and it goes in the report.
- `scripts/01_sanity.py` → **Figure 1**: (a) vocalization rate over time with the DLC-derived encounter window overlaid — *Yael's requested sanity check*; (b) positives per CV fold per session — *Yael's other requested check*; (c) peri-event population PSTH around voc onsets (does anything modulate at all?); (d) inventory table.
- Repo hygiene: `.gitignore` (results/, figures/, `__pycache__/`, LaTeX aux) and `references.bib` with the three keys.

### Person 2 — **Kesem**: core models, lag sweep, statistics
*This is the minimal deliverable Yael asked to keep simple and well-defined.*

- `models.py` — the four-model ladder M1–M4 plus M0, and the causal refit variant; L2 logistic regression with inner-loop `C` selection; class weighting. **Get M3 (neural-only, current + previous) working and validated first** — it is the core result; the rest of the ladder exists to contextualize it.
- `evaluate.py` — pooled out-of-fold PR-AUC, log loss, ROC-AUC, base-rate-normalized PR-AUC; circular-shift null (1000 shifts) and empirical *p*; results serialized to `results/*.json`.
- `scripts/02_ladder.py` → **Figure 2 (headline)**: the four models × 7 sessions, PR-AUC and log loss, with the circular-shift null band. The core claim of the project is read off this figure: M3 vs M0/M1/M2. Add the causal refit of M3/M4 as a second row of the same figure.
- `scripts/03_lag_sweep.py` → **Figure 3**: PR-AUC vs neural lag τ on a dense grid from −500 ms to +1000 ms, using a *single* lag per point so the curve is interpretable, causal region (τ ≥ +66.5 ms) shaded, one line per session. Shows how far the information extends in each direction and supplies the secondary predictive claim.
- Also produces the example-session trace (true voc times vs decoded probability over time) — the figure `main.tex` already promises.
- Writes the decoding-vs-prediction definition paragraph in the report.

### Person 3 — **Jonathan**: region analysis & bout onset
- `regions.py` — grouping map (PL5+PL2/3→PL; ILA5+ILA6a+ILA2/3→ILA; ACAd5+ACAv6a→ACA; MOs1+MOs2/3+MOs5→MOs; LSr→LS; STR/TTd/DP/MS/OLF/ACB as-is). Two families: **region-only** and **drop-region**. *(Shuffle-region is out of scope — it is a third result to interpret and write up for little added evidence.)*
- **Matched subsampling is mandatory** — region cell counts differ 4× within a mouse, so an unmatched comparison just measures how many cells each region contributed. Fix *n* = min cell count across the compared regions, draw **B = 50** subsamples, report the distribution not a point estimate. M7 compares PL/ACA/ILA (n≈19); M8 compares LS/DP/TTd/PL/STR/ILA (n≈13).
- `scripts/04_regions.py` → **Figure 4**: per-mouse region importance, M7 and M8 in separate panels (disjoint regions — do not merge).
- `bouts.py` + `scripts/05_bouts.py` → **Figure 5**: bout-onset decoding. **Restrict evaluation to bins with no vocalization in the preceding *G* seconds**, then ask which of those silent bins becomes a bout onset — otherwise vocal history trivially predicts continuation and the result is circular. N is small (57–129 onsets/session), so report the circular-shift null alongside every number.

### All three
- **Up front:** revise `main.tex` with the seven corrections above and Yael's two points — this doubles as the revised characterization report. Correction 6 (decoding, not prediction) touches the Biological motivation, Mathematical formulation, Target and Planned-analysis sections, so agree the wording together before anyone edits. Do this early: it is the shared definition the code has to match.
- **At the end:** each drafts the Results subsection for their own figures; one person merges and edits for a single voice. The report is 4 pages excluding title page, refs and figures.

---

## Order of work (no dates — just dependencies)

There is exactly one blocking dependency in this project: **the contract**. Everything else runs in parallel.

```
  P1: contract (data.py + features.py + splits.py)  ── FREEZE ──┐
        │                                                        │
        ├─ P1: 00_inventory  →  01_sanity  →  Fig 1              │
        │                                                        │
  ......│....... P2 and P3 stub against a synthetic frame .......│
        │                                                        ▼
        ├─ P2: M3 neural-only decoder  →  [GATE: verification #8]
        │        └─ 4-model ladder + causal refit → Fig 2 ──→ lag sweep → Fig 3
        │                                     └─ circular-shift nulls, p-values
        └─ P3: region grouping + subsampling
                 └─ regions M7 → regions M8 → Fig 4
                 └─ bout onset → Fig 5
                                              ↓
                            all three: results freeze → report → zip
```

**Sequencing rules:**
1. P1 freezes the contract **first**, before anything else. Until then P2 and P3 build against a synthetic `AnalysisFrame` with the same fields — they must not wait, and must not write their own loaders.
2. **Nobody proceeds past verification gate #8.** If M3 (neural-only) can't beat the base rate on the three high-rate M7 sessions, lag sweeps and region comparisons are meaningless. Fix it there.
3. P2's ladder (Fig 2) comes before the lag sweep (Fig 3); P3's regions (Fig 4) come before bout onset (Fig 5). Within each person, finish the first before starting the second.
4. Results freeze together, then all three write. Each person drafts the Results paragraph for their own figures.

**Runtime is not a consideration.** Set every resampling parameter at full strength — 1000 circular shifts, B = 50 matched subsamples, a dense lag grid. These cost CPU, not your time. The only thing worth minimising is the amount of code that has to be written and understood, which is why the contract freeze matters more than any optimisation.

---

## Scope: minimal but good

**In (this is the deliverable):**
- Encounter-window restriction, non-overlapping 100 ms bins, blocked CV with gap
- Sanity checks: vocalization rate over time, positives per fold, peri-event PSTH *(Fig 1 — Yael required)*
- The four-model ladder — time-only, vocal-history-only, **neural-only (core)**, neural + vocal-history — plus M0 and the causal refit, scored with PR-AUC + log loss *(Fig 2 — Yael required)*
- Lag sweep, dense grid over τ ∈ [−500, +1000] ms with the causal region shaded *(Fig 3 — answers Yael's prediction-vs-decoding question)*
- Circular-shift null, 1000 shifts, with empirical *p*
- Region analysis, **simplified in code but not in statistics**: region-only + drop-region families only, B = 50 matched subsamples *(Fig 4 — your registered research question)*
- Bout onset restricted to silent bins *(Fig 5 — Yael listed this under minimal requirements)*
- `references.bib`, `.gitignore`, `results/session_inventory.csv`, fixed seeds

**Out (optional extensions — mention in Discussion as "what we would do next", don't build):**
- M2b behaviour-only control *(cheap and genuinely useful — build it only if the ladder lands early)*
- Shuffle-region family
- Leave-one-session-out generalization within a mouse
- Any deep-learning / non-linear model
- Separating "neural history adds over the concurrent bin" as its own result — current + previous is a single input type per Yael and `main.tex`
- Raw-spike re-binning (you chose to shift the provided `spikeCounts100ms` instead)
- The `spikeCounts33ms` axis, raw video, and raw audio

---

## Verification

1. **Contract smoke test** — `python scripts/00_inventory.py` prints all 33 sessions with `n_voc`, `n_cells`, encounter window bounds and pass/fail reason; assert the included set is exactly the 7 sessions in the table above, and that no session was loaded with a defaulted or repaired field.
2. **Encounter window** — assert the DLC-derived window lands within 300–620 s and covers 30–40% of the session for all 7, *and* that it is still detected in `M7_Male_3` / `M2_Female_3` (zero-vocalization sessions), proving it is independent of audio.
3. **Lag-indexing assertion** — a unit test asserting `neural_at_lag(..., k)` returns a window spanning `[t_bin − 33.23k − 49.8 ms, t_bin − 33.23k + 49.8 ms)`, and in particular that it ends before `t_bin` iff `k ≥ 2`. The core decoder M3 uses `k = 0` *by design*; this test exists so the **secondary** causal claim (M5, and the shaded region of Figure 3) is trustworthy.
4. **Decimation** — assert selected `frame_idx` are ≥3 apart, so no two feature columns share spikes.
5. **Fold health** — `01_sanity.py` fails loudly if any test fold has <20 positives.
6. **Null calibration** — run the full pipeline with the circular-shift null: pooled PR-AUC must sit at the base rate (±noise) and log loss at the entropy of the base rate. If a shuffled model beats base rate, there is leakage — stop and find it.
7. **Lag-asymmetry probe** — run the core decoder at τ = −500 ms (neural *after* the bin) and τ = +500 ms (neural *before*). The two must differ; identical numbers mean the lag indexing collapsed and Figure 3 is meaningless.
8. **Decoding sanity (gate)** — M3 (neural-only, current + previous) must beat M0/M1 on at least the three high-rate M7 sessions. If the core decoder cannot beat the base rate, nothing further in the ladder is interpretable — debug this before touching lags or regions.
9. **Reproducibility** — fixed seeds; `results/session_inventory.csv`, fold indices, and hyperparameters written to disk; `main.tex` cites the exact session list.

---

## Open question for Yael/Shai — send by email now, don't wait

`sessionParams.vocSyncTime` (0–7.1 s across sessions) — is it already applied to `vocalizationTimes`, or must it be added? For M7/M8 the vocalizations land cleanly inside the DLC-derived encounter window, which suggests it is already applied. But in `M2_Female_1`, 7.1% of vocalization times fall *past the end of the video*, which suggests otherwise for at least some sessions.

It does not block the 7 usable sessions, so **start work assuming it is already applied** and note the assumption in the report. Yael is away from early August, so send the question immediately rather than saving it for a meeting.
