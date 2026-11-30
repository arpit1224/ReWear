"""
CONDITION GRADING
=================
Preliminary rules (all thresholds in config.yaml -> grading):

  D  if total damage > c_max_pct (8%)
     OR the garment has >= d_min_hole_count holes ("multiple holes")
     OR any single hole covers >= d_single_hole_pct (1%) of the garment   <- severe even if total is small
  A  if there are no defects
     OR exactly one defect, it is a STAIN, and it covers <= a_max_spot_pct (0.1%)  <- "one very small spot"
  B  if total damage < b_max_pct (2%)
  C  otherwise (2% - 8%)

Uncertainty handling - "do not assign a confident grade when the model is uncertain":
the grade is recomputed under several plausible alternatives
  1. all detections                  (the main estimate)
  2. only high-confidence detections (what if the low-confidence ones are false alarms?)
  3. all mask areas 25% smaller      (masks are never pixel-perfect)
  4. all mask areas 25% larger
If these scenarios do not all give the same grade, the prediction is near a grading
boundary or depends on an uncertain detection, so it is marked NEEDS HUMAN REVIEW and
all possible grades are reported.
"""
from .damage import combine_views

GRADE_ORDER = "ABCD"


def grade_from_measurements(defects, total_pct, g):
    """defects: list of (class, area_pct) for one scenario. Returns (grade, reason)."""
    holes = [a for c, a in defects if c == "hole"]
    if total_pct > g["c_max_pct"]:
        return "D", f"total damage {total_pct:.2f}% > {g['c_max_pct']}%"
    if len(holes) >= g["d_min_hole_count"]:
        return "D", f"{len(holes)} holes (>= {g['d_min_hole_count']} counts as multiple holes)"
    if holes and max(holes) >= g["d_single_hole_pct"]:
        return "D", f"a single hole covers {max(holes):.2f}% of the garment (>= {g['d_single_hole_pct']}%)"
    if not defects:
        return "A", "no defects detected"
    if len(defects) == 1 and defects[0][0] == "stain" and defects[0][1] <= g["a_max_spot_pct"]:
        return "A", f"one very small stain ({defects[0][1]:.3f}% <= {g['a_max_spot_pct']}%)"
    if total_pct < g["b_max_pct"]:
        return "B", f"minor damage {total_pct:.2f}% < {g['b_max_pct']}%"
    return "C", f"moderate damage {total_pct:.2f}% ({g['b_max_pct']}-{g['c_max_pct']}%)"


def _scenario(views, config, keep, scale):
    defects = [(d.cls, d.area_pct * scale) for v in views for d in v.defects if keep(d)]
    total = combine_views(views, config["views"], keep=keep, area_scale=scale)
    grade, reason = grade_from_measurements(defects, total, config["grading"])
    return {"grade": grade, "reason": reason, "damage_pct": round(total, 4), "n_defects": len(defects)}


def assess_grade(views, config, extra_review_reasons=()):
    """Grade the garment and decide whether a human needs to check it."""
    g = config["grading"]
    conf_ok = config["detection"]["conf_confident"]
    u = g["area_uncertainty_rel"]
    everything = lambda d: True
    confident = lambda d: d.confidence >= conf_ok

    scenarios = {
        "all detections": _scenario(views, config, everything, 1.0),
        "high-confidence detections only": _scenario(views, config, confident, 1.0),
        f"mask areas -{int(u * 100)}%": _scenario(views, config, everything, 1.0 - u),
        f"mask areas +{int(u * 100)}%": _scenario(views, config, everything, 1.0 + u),
    }
    main = scenarios["all detections"]
    possible = sorted({s["grade"] for s in scenarios.values()}, key=GRADE_ORDER.index)

    reasons = list(extra_review_reasons)
    if len(possible) > 1:
        for name, s in scenarios.items():
            if s["grade"] != main["grade"]:
                reasons.append(f"Grade would be {s['grade']} with {name} ({s['reason']}).")
    low_conf = [d for v in views for d in v.defects if d.low_confidence]

    status = "NEEDS HUMAN REVIEW" if reasons else "CONFIDENT"
    return {
        "grade": main["grade"],
        "grade_reason": main["reason"],
        "status": status,
        "possible_grades": possible,
        "review_reasons": reasons,
        "low_confidence_detections": [
            f"{v.view} #{d.id} {d.cls} (confidence {d.confidence:.2f})"
            for v in views for d in v.defects if d.low_confidence
        ],
        "model_low_confidence": bool(low_conf),
        "scenarios": scenarios,
    }
