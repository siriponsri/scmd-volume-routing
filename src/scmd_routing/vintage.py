"""Compare finalised and mixed-vintage inputs with identical finalised outcomes."""

from .metrics import MAIN_METRICS, metric_rows
from .panel import PAIR_KEY, shift_month
from .routing import PRIMARY

REFERENCES = ("trust_lightgbm", "shifted_mean")


def vintage_effects(eligible, scored, mixed_eligible, mixed_scored):
    arms = (PRIMARY, *REFERENCES)
    common = scored.merge(mixed_scored, on=PAIR_KEY, suffixes=("", "_mixed"), validate="one_to_one")

    def changes(final, mixed):
        matched = len(final[PAIR_KEY].merge(mixed[PAIR_KEY], on=PAIR_KEY, validate="one_to_one"))
        return {"final": len(final), "mixed": len(mixed), "common": matched,
                "lost": len(final) - matched, "added": len(mixed) - matched}

    def effects(rows):
        if rows.empty:
            return None
        if not rows["actual"].eq(rows["actual_mixed"]).all():
            raise ValueError("Mixed-vintage sensitivity changed finalised targets")
        initial = metric_rows(rows, arms)
        mixed = rows[[*PAIR_KEY, "actual", "origin_unit_cost", *arms]].copy()
        mixed[list(arms)] = rows[[f"{arm}_mixed" for arm in arms]].to_numpy()
        # Both paired evaluations use the same finalised-origin cost weights.
        alternative = metric_rows(mixed, arms)
        return {
            "rows": len(rows), "final": initial, "mixed": alternative,
            "mixed_minus_final": {arm: {
                metric: (alternative[arm][metric] - initial[arm][metric]
                         if initial[arm][metric] is not None else None)
                for metric in MAIN_METRICS
            } for arm in arms},
            "challenger_minus_reference": {label: {
                "rmsle_vs_trust_lightgbm": values[PRIMARY]["rmsle"] - values["trust_lightgbm"]["rmsle"],
                "wape_vs_shifted_mean": values[PRIMARY]["wape"] - values["shifted_mean"]["wape"],
            } for label, values in (("final", initial), ("mixed", alternative))},
        }

    months = {}
    for origin in sorted(eligible["year_month"].unique()):
        months[shift_month(origin, 3)] = {
            "eligible": changes(eligible.loc[eligible["year_month"].eq(origin)],
                                mixed_eligible.loc[mixed_eligible["year_month"].eq(origin)]),
            "scored": changes(scored.loc[scored["year_month"].eq(origin)],
                              mixed_scored.loc[mixed_scored["year_month"].eq(origin)]),
            "paired": effects(common.loc[common["year_month"].eq(origin)]),
        }
    return {
        "eligible": changes(eligible, mixed_eligible), "scored": changes(scored, mixed_scored),
        "paired": effects(common), "by_target_month": months,
    }
