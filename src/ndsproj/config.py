"""Project-wide constants.

Every number here is either fixed by the experiment (frame rate, bin width) or
was chosen once, in the plan, and must stay identical across the three parts of
the analysis. Nothing here should be tuned per session.
"""

from pathlib import Path

# --- paths ---------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# --- reproducibility -----------------------------------------------------
SEED = 20260804

# --- time axis -----------------------------------------------------------
# DLC frames arrive at ~30.09 Hz; dt is read per session, this is a sanity bound.
FRAME_DT_NOMINAL = 0.03323  # s
FRAME_DT_TOLERANCE = 0.002  # s

# spikeCounts100ms[:, i] is a CENTERED 3-frame sum of spikeCounts33ms, i.e. it
# spans [t_i - 49.8 ms, t_i + 49.8 ms).  Verified against raw cells.spikes:
#   sc33 is centered on t_i  (99.87% exact match vs ~88% for left/right edges)
#   sc100[:, i] == sc33[:, i-1] + sc33[:, i] + sc33[:, i+1]  (99.35% exact)
SC100_SPAN_FRAMES = 3
SC100_HALF_WIDTH = 0.0498  # s, half-width of one 100 ms column

# Decimate by this factor so consecutive analysis bins share no spikes.
DECIMATE = SC100_SPAN_FRAMES  # 3 frames -> non-overlapping 100 ms bins, ~10 Hz

# A neural column at frame shift k spans [t - dt*k - 49.8ms, t - dt*k + 49.8ms).
# It ends before the target bin iff k >= 2.  k < 2 leaks future spikes.
MIN_CAUSAL_LAG_FRAMES = 2

# --- model inputs (plan: "current + previous", L = 4 previous windows) ----
NEURAL_LAGS_FRAMES = (0, 3, 6, 9, 12)  # 0/100/200/300/400 ms  -- core model
NEURAL_LAGS_CAUSAL_FRAMES = (2, 5, 8, 11)  # causal refit, all windows end before t
VOCAL_HISTORY_BINS = 4  # L, in decimated 100 ms bins

# --- labels --------------------------------------------------------------
BOUT_GAP_S = 0.5  # primary definition of a new vocalization bout
BOUT_GAP_S_SENSITIVITY = 1.0

# --- session inclusion (plan section "Inclusion criteria") ---------------
INCLUDE_MICE = ("M7", "M8")
INCLUDE_STIM = ("Female",)
MIN_VOCALIZATIONS = 100

# --- encounter window detection -----------------------------------------
# The stimulus mouse occupies DLC columns 24:48 and is all-NaN outside the
# encounter.  A frame counts as "stimulus present" when at least this many of
# its 8 likelihood columns clear the threshold.
STIM_DLC_COL_START = 24
DLC_LIKELIHOOD_THRESHOLD = 0.9
MIN_TRACKED_BODYPARTS = 4
PRESENCE_SMOOTH_S = 10.0
PRESENCE_SMOOTH_FRACTION = 0.3

# --- cross-validation ----------------------------------------------------
N_FOLDS = 5
MIN_POSITIVES_PER_FOLD = 20

# --- brain area grouping (merge cortical layers) -------------------------
AREA_GROUP_PREFIXES = (
    ("ACAd", "ACA"),
    ("ACAv", "ACA"),
    ("ILA", "ILA"),
    ("MOs", "MOs"),
    ("PL", "PL"),
    ("LSr", "LS"),
    ("STR", "STR"),
    ("TTd", "TTd"),
    ("DP", "DP"),
    ("OLF", "OLF"),
    ("ACB", "ACB"),
    ("MS", "MS"),
)
