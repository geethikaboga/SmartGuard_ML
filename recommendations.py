"""
recommendations.py
==================
MODULE 6 - ALERTS AND RECOMMENDATIONS

Turns drift results + (optional) performance results into a clear,
rule-based recommendation. The system only RECOMMENDS retraining - it never
retrains the model automatically. A human makes the final decision.

Key idea for the viva:
    Data drift does NOT automatically mean the model got worse.
    The inputs can change in ways the model handles well. Only real labels
    can prove a performance drop. So:
      - drift + confirmed performance drop  -> retrain recommended
      - drift + no labels                   -> consider retraining, collect labels to confirm
      - drift + performance still fine      -> monitor closely, retraining not needed yet
"""

DEFAULT_PERF_DROP_THRESHOLD = 0.05   # 5 percentage points

DRIFT_VS_PERFORMANCE_NOTE = (
    "Data drift means the INPUT data has changed compared to the training data. "
    "It does not automatically mean the model's predictions have become worse - "
    "the model may still handle the new data well. Only ground-truth labels can "
    "confirm a real performance drop."
)


def generate_recommendation(drift_summary, perf_result=None,
                            perf_drop_threshold=DEFAULT_PERF_DROP_THRESHOLD):
    """
    Returns a dict:
      action      -> short decision text
      level       -> "high" | "medium" | "low"   (used for colours / alerts)
      reasons     -> list of reasons that led to the decision
      next_steps  -> list of suggested actions
      note        -> drift vs performance explanation
    """
    severity = drift_summary["overall_severity"]
    drifted = drift_summary["drifted_features"]
    labels = bool(perf_result and perf_result.get("labels_available"))
    drop = perf_result.get("max_drop") if labels else None
    degraded = labels and drop is not None and drop >= perf_drop_threshold

    reasons = [f"Overall drift severity is {severity.upper()} "
               f"({drift_summary['n_drifted']} of {drift_summary['n_checked']} features affected)."]
    if drifted:
        reasons.append("Most affected features: " + ", ".join(drifted[:5]))
    if labels:
        if degraded:
            reasons.append(f"Performance dropped by up to {drop * 100:.1f} percentage points "
                           f"(threshold: {perf_drop_threshold * 100:.0f}).")
        else:
            reasons.append(f"Performance is stable: largest drop is {max(drop, 0) * 100:.1f} "
                           f"percentage points (threshold: {perf_drop_threshold * 100:.0f}).")
    else:
        reasons.append("No ground-truth labels in this batch, so performance could not be checked.")

    # ----- Decision rules (checked from most to least serious) -----
    if degraded and severity in ("High", "Medium"):
        action, level = "RETRAIN RECOMMENDED", "high"
        steps = ["Retrain the model using recent, correctly labeled data.",
                 "Investigate the root cause of the drift in the top affected features.",
                 "Validate the new model on a hold-out set before replacing the current one."]
    elif degraded:
        action, level = "RETRAIN RECOMMENDED", "high"
        steps = ["Performance dropped although input drift is low - this can be CONCEPT drift "
                 "(the relationship between inputs and labels changed).",
                 "Retrain with recent labeled data and check label quality."]
    elif severity == "High" and not labels:
        action, level = "CONSIDER RETRAINING", "medium"
        steps = ["Collect ground-truth labels for this batch to confirm whether performance dropped.",
                 "Check the data pipeline / data source of the most affected features.",
                 "Prepare a retraining dataset in case performance is confirmed to be lower."]
    elif severity == "High":
        action, level = "MONITOR CLOSELY", "medium"
        steps = ["Strong drift, but the model still performs well on this batch.",
                 "Keep monitoring the next batches; retrain if performance starts to fall.",
                 "Investigate why the affected features changed."]
    elif severity == "Medium":
        action, level = "MONITOR", "medium"
        steps = ["Moderate drift in a few features - review them in the Drift Detection page.",
                 "Continue monitoring upcoming batches; no retraining needed right now."]
    else:
        action, level = "NO ACTION NEEDED", "low"
        steps = ["Incoming data is consistent with the training data.",
                 "Continue routine monitoring."]

    return {"action": action, "level": level, "reasons": reasons,
            "next_steps": steps, "note": DRIFT_VS_PERFORMANCE_NOTE}