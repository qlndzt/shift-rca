"""Evidence extraction: z-scores, pattern classification, onset detection per metric."""

import numpy as np
from sklearn.preprocessing import RobustScaler

from .patterns import classify_pattern

ONSET_SIGMA_FACTOR = 2.0


def compute_onset(anomal_values, anomal_times, normal_mean, normal_std, inject_time):
    """Find the onset offset of the first clear excursion beyond the normal range.

    When real timestamps are available, the return value is seconds since
    ``inject_time``. Otherwise, it falls back to the sample offset inside the
    anomalous window.
    """
    threshold = normal_mean + ONSET_SIGMA_FACTOR * normal_std
    for i, val in enumerate(anomal_values):
        if val > threshold:
            if anomal_times is None:
                return float(i)
            return float(anomal_times[i] - inject_time)
    return float("inf")


def compute_metric_evidence(
    normal_df,
    anomal_df,
    inject_time,
    use_patterns=True,
    anomal_times=None,
    manual_patterns=None,
):
    """Compute per-metric evidence: z-score, and optionally pattern + onset time.

    Args:
        use_patterns: If False, skips pattern classification and onset detection
                      (ablation mode — evidence contains only z-scores).
    """
    evidence = []
    manual_patterns = manual_patterns or {}

    for col in normal_df.columns:
        a = normal_df[col].to_numpy()
        b = anomal_df[col].to_numpy()

        # Z-score (same as baro.py)
        scaler = RobustScaler().fit(a.reshape(-1, 1))
        zscores = scaler.transform(b.reshape(-1, 1))[:, 0]
        score = float(np.max(zscores))

        entry = {
            "metric": col,
            "zscore": score,
            "pattern": None,
            "pattern_source": None,
            "onset": None,
        }

        if use_patterns:
            if col in manual_patterns:
                entry["pattern"] = manual_patterns[col]
                entry["pattern_source"] = "manual"
            else:
                entry["pattern"] = classify_pattern(a, b)
                entry["pattern_source"] = "heuristic"

            normal_mean = np.mean(a)
            normal_std = np.std(a) + 1e-12
            entry["onset"] = compute_onset(b, anomal_times, normal_mean, normal_std, inject_time)

        evidence.append(entry)

    evidence.sort(key=lambda x: x["zscore"], reverse=True)
    return evidence
