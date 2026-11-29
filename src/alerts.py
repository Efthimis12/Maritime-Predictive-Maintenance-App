"""
alerts.py
---------
Small shared module with the alert rule used by train.py, predict.py
and app.py, so that the same logic is never written twice.

Raw rule : risk_score >= ALERT_THRESHOLD            (can flicker on/off)
Final rule: raw rule true for ALERT_PERSISTENCE consecutive cycles
"""

import numpy as np

ALERT_THRESHOLD = 0.5     # default risk threshold
ALERT_PERSISTENCE = 3     # consecutive cycles above the threshold to confirm an alert
FAILURE_WINDOW = 30       # cycles before failure that count as "at risk" (label = 1)


def sustained_alert(flags, k=ALERT_PERSISTENCE):
    """
    flags: boolean array, one value per cycle (True = risk above threshold).
    Returns a boolean array that is True at cycle i only if flags were
    True for the last k cycles (cycles i-k+1 ... i).
    Only past values are used, so it works in real time.
    """
    flags = np.asarray(flags, dtype=int)
    if k <= 1:
        return flags.astype(bool)
    # np.convolve with a vector of ones = sum of the last k values
    counts = np.convolve(flags, np.ones(k, dtype=int))[: len(flags)]
    return counts >= k