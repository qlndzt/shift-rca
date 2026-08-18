"""Anomaly pattern constants and classification logic."""

import numpy as np
from scipy.stats import linregress

# Anomaly pattern constants
STEP_UP = "STEP_UP"           # sudden sustained increase (cpu fault signature)
RAMP_UP = "RAMP_UP"           # gradual increase (memory leak signature)
JITTER = "JITTER"             # high-variance erratic (packet loss signature)
LEVEL_SHIFT = "LEVEL_SHIFT"   # permanent baseline change (delay injection signature)
SPIKE = "SPIKE"               # brief sharp peaks (disk I/O signature)
ERROR_BURST = "ERROR_BURST"   # count metric jumping from ~0 (code fault signature)


def classify_pattern(normal_values, anomal_values):
    """Classify the anomaly pattern of a metric based on statistical features."""
    normal_var = np.var(normal_values)
    anomal_var = np.var(anomal_values)
    var_ratio = anomal_var / (normal_var + 1e-12)

    normal_mean = np.mean(normal_values)
    normal_std = np.std(normal_values) + 1e-12

    # Check for ERROR_BURST: near-zero normal, then significant anomal values
    if normal_mean < 1e-6 and np.max(anomal_values) > 1e-3:
        return ERROR_BURST

    # Slope of anomal period (linear trend)
    if len(anomal_values) > 2:
        x = np.arange(len(anomal_values))
        slope, _, _, _, _ = linregress(x, anomal_values)
        slope_normalized = slope / normal_std
    else:
        slope_normalized = 0.0

    # Shift speed: fraction of early anomal points (first 20%) exceeding normal threshold
    threshold = normal_mean + 2 * np.std(normal_values)
    early_count = max(1, len(anomal_values) // 5)
    early_fraction = np.mean(anomal_values[:early_count] > threshold)

    # Classification logic
    if var_ratio > 10 and abs(slope_normalized) < 0.5:
        return JITTER
    if slope_normalized > 1.0:
        if early_fraction > 0.5:
            return STEP_UP
        else:
            return RAMP_UP
    if early_fraction > 0.7:
        return STEP_UP
    if var_ratio > 5 and early_fraction < 0.3:
        return SPIKE
    if np.mean(anomal_values) > threshold:
        return LEVEL_SHIFT

    return LEVEL_SHIFT
