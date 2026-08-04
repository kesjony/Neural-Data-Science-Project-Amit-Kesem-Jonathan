"""Neural Data Science project 4 - decoding vocalizations from neural activity.

Layered so the three parts of the project can be developed independently:

    config      constants shared by everything
    data        session loading, encounter window, binning, labels   (part 1)
    features    model inputs: neural lags, vocal history, time       (part 1)
    splits      blocked cross-validation with a gap                  (part 1)
    models      the four-model ladder                                (part 2)
    evaluate    PR-AUC / log loss, circular-shift null               (part 2)
    regions     region grouping and matched subsampling              (part 3)
    bouts       bout-onset labels and silent-bin restriction         (part 3)
    figures     shared plotting style
"""

from . import config
from .data import (
    AnalysisFrame,
    Session,
    SessionUnusable,
    bout_onsets,
    build_analysis_frame,
    find_encounter_window,
    group_area,
    load_included_sessions,
    load_session,
    session_paths,
)
from .features import (
    behavior_features,
    lag_is_causal,
    lag_span_seconds,
    neural_at_lag,
    neural_design,
    time_features,
    vocal_history,
)
from .splits import (
    Fold,
    blocked_cv,
    fold_positive_report,
    pooled_predictions,
    required_gap_bins,
)

__all__ = [
    "config",
    "AnalysisFrame",
    "Session",
    "SessionUnusable",
    "bout_onsets",
    "build_analysis_frame",
    "find_encounter_window",
    "group_area",
    "load_included_sessions",
    "load_session",
    "session_paths",
    "behavior_features",
    "lag_is_causal",
    "lag_span_seconds",
    "neural_at_lag",
    "neural_design",
    "time_features",
    "vocal_history",
    "Fold",
    "blocked_cv",
    "fold_positive_report",
    "pooled_predictions",
    "required_gap_bins",
]
