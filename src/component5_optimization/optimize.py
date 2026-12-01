"""Component 5 — multiobjective candidate selection and ranking.

rank(candidates_df, w_compat=0.5, w_tm=0.5, method="weighted", top_n=100,
     ood_policy="separate") -> DataFrame

Pure optimization: no model, no training, no external data. It consumes the completed
candidate table (C2's `similarity_score`, C3's `compatibility_score`, C4's `predicted_tm`)
and returns it ordered, with the ranking columns appended.

**Why normalization is not optional.** The two objectives have incomparable scales:
`compatibility_score` is a probability on (0, 1) while `predicted_tm` is degrees Celsius,
and C4's predictions compress toward the training mean (sd(pred)/sd(actual) = 0.70), so on
a real candidate list Tm spans only a few degrees. Summing the raw columns would let
compatibility decide every ranking whatever the weights say. Both objectives are therefore
min-max normalized over the retained candidate set before they are combined, which makes
`w_tm` mean what it claims.

**The out-of-domain problem.** C2 retrieves enzymes from Rhea (236k proteins) while C3 was
trained on ReactZyme (178k enzymes, 10,776 reactions), so many candidates are scored by a
model that never saw their chemistry — a low `compatibility_score` can mean "predicted
incompatible" or "outside the training distribution", and those are not the same claim.
`ood_policy` decides what to do about it, keyed on a boolean coverage column. C3 does not
yet emit that column; `coverage_col` names it, and a policy that needs it says so rather
than quietly assuming every candidate is in domain.
"""

import numpy as np
import pandas as pd

OBJECTIVES = {"compatibility_score": "norm_compatibility", "predicted_tm": "norm_tm"}
COVERAGE_COL = "in_domain"
OOD_POLICIES = ("separate", "exclude", "include")
METHODS = ("weighted", "pareto")

RANKING_COLUMNS = ["norm_compatibility", "norm_tm", "objective_score", "tier", "rank"]


def min_max_normalize(values: pd.Series) -> np.ndarray:
    """Scale to [0, 1]. A constant objective maps to 0.5 (contributes nothing to ordering);
    NaN maps to 0.0, so an unscorable candidate sinks rather than disappearing."""
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = numeric[np.isfinite(numeric)]
    if len(finite) == 0:
        return np.zeros(len(numeric))
    low, high = finite.min(), finite.max()
    if high == low:
        return np.where(np.isfinite(numeric), 0.5, 0.0)
    return np.where(np.isfinite(numeric), (numeric - low) / (high - low), 0.0)


def pareto_fronts(objectives: np.ndarray) -> np.ndarray:
    """Non-dominated sort. `objectives` is (n, k), all maximized. Returns 1-based front
    index per row: 1 = non-dominated, 2 = non-dominated once front 1 is removed, and so on.

    p dominates q when p is >= q on every objective and > q on at least one.
    """
    n = len(objectives)
    if n == 0:
        return np.zeros(0, dtype=int)
    at_least_as_good = (objectives[:, None, :] >= objectives[None, :, :]).all(axis=2)
    strictly_better = (objectives[:, None, :] > objectives[None, :, :]).any(axis=2)
    dominates = at_least_as_good & strictly_better          # dominates[p, q]

    fronts = np.zeros(n, dtype=int)
    remaining = np.ones(n, dtype=bool)
    current = 1
    while remaining.any():
        dominated_by_remaining = (dominates[np.ix_(remaining, remaining)]).any(axis=0)
        front_members = np.flatnonzero(remaining)[~dominated_by_remaining]
        fronts[front_members] = current
        remaining[front_members] = False
        current += 1
    return fronts


def _validate(candidates_df, w_compat, w_tm, method, ood_policy, coverage_col):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
    if ood_policy not in OOD_POLICIES:
        raise ValueError(f"unknown ood_policy {ood_policy!r}, expected one of {OOD_POLICIES}")
    if w_compat < 0 or w_tm < 0:
        raise ValueError("weights must be non-negative")
    if w_compat + w_tm == 0:
        raise ValueError("weights cannot both be zero")
    missing = [c for c in OBJECTIVES if c not in candidates_df.columns]
    if missing:
        raise ValueError(f"candidates_df is missing {missing} — run C3's add_compatibility "
                         "and C4's add_property first")
    if ood_policy != "include" and coverage_col not in candidates_df.columns:
        raise ValueError(
            f"ood_policy={ood_policy!r} needs the boolean coverage column {coverage_col!r}, "
            "which is not in candidates_df. C3 does not emit one yet: either add it "
            "upstream, pass coverage_col=<your column>, or use ood_policy='include' to rank "
            "every candidate together."
        )


def rank(candidates_df: pd.DataFrame, w_compat: float = 0.5, w_tm: float = 0.5,
         method: str = "weighted", top_n: int = 100, ood_policy: str = "separate",
         coverage_col: str = COVERAGE_COL) -> pd.DataFrame:
    """Rank candidates on compatibility and predicted Tm.

    Weights are normalized to sum to 1, so (1, 1) and (0.5, 0.5) behave identically.

    Order of operations: `ood_policy` is applied first (so an "exclude" run still returns
    up to `top_n` usable candidates rather than top_n-minus-the-excluded), then the cap to
    `top_n` by `compatibility_score`, then normalization over everything retained, then the
    method's ordering. Normalizing across both tiers keeps `objective_score` comparable
    between them even though they are ranked separately.

    Columns added: norm_compatibility, norm_tm, objective_score, tier, rank (1-based), and
    pareto_front when method="pareto".
    """
    _validate(candidates_df, w_compat, w_tm, method, ood_policy, coverage_col)
    weight_compat = w_compat / (w_compat + w_tm)
    weight_tm = w_tm / (w_compat + w_tm)

    empty = candidates_df.iloc[:0].copy()
    if ood_policy == "include":
        in_domain = pd.Series(True, index=candidates_df.index)
    else:
        in_domain = candidates_df[coverage_col].fillna(False).astype(bool)

    primary = candidates_df[in_domain]
    secondary = empty if ood_policy != "separate" else candidates_df[~in_domain]

    # cap each tier independently, so the flagged tier can never crowd out the ranked one
    def cap(frame):
        if top_n is None or len(frame) <= top_n:
            return frame
        order = frame["compatibility_score"].rank(ascending=False, method="first")
        return frame[order <= top_n]

    # tier is attached before concat: a candidate table may carry duplicate index labels
    # (e.g. from pd.concat upstream), so membership must not be decided by the index
    primary = cap(primary).assign(tier="in_domain")
    secondary = cap(secondary).assign(tier="out_of_domain")
    retained = pd.concat([primary, secondary])
    if len(retained) == 0:
        out = candidates_df.iloc[:0].assign(
            norm_compatibility=pd.Series(dtype=float), norm_tm=pd.Series(dtype=float),
            objective_score=pd.Series(dtype=float), tier=pd.Series(dtype=object),
            rank=pd.Series(dtype=int))
        return out.assign(pareto_front=pd.Series(dtype=int)) if method == "pareto" else out

    scored = retained.assign(**{
        normalized: min_max_normalize(retained[raw]) for raw, normalized in OBJECTIVES.items()
    })
    scored["objective_score"] = (weight_compat * scored["norm_compatibility"]
                                 + weight_tm * scored["norm_tm"])

    if method == "pareto":
        scored["pareto_front"] = 0
        for tier in ("in_domain", "out_of_domain"):
            rows = scored["tier"] == tier
            if rows.any():
                scored.loc[rows, "pareto_front"] = pareto_fronts(
                    scored.loc[rows, ["norm_compatibility", "norm_tm"]].to_numpy())
        sort_by = ["tier_order", "pareto_front", "objective_score"]
        ascending = [True, True, False]
    else:
        sort_by, ascending = ["tier_order", "objective_score"], [True, False]

    scored["tier_order"] = (scored["tier"] == "out_of_domain").astype(int)
    scored = scored.sort_values(sort_by, ascending=ascending, kind="mergesort")
    scored["rank"] = np.arange(1, len(scored) + 1)
    return scored.drop(columns="tier_order")


def weight_sensitivity(candidates_df: pd.DataFrame, k: int = 10, n_steps: int = 11,
                       **rank_kwargs) -> pd.DataFrame:
    """Sweep w_tm from 0 to 1 and report how the top-k selection moves.

    Per step: the top-k accessions, how many are shared with the compatibility-only
    ranking (w_tm=0) and with the previous step, and the rank-1 pick. A selection that
    barely moves across the sweep means one objective is doing all the work — which is the
    thing to check before defending a particular weighting.
    """
    rank_kwargs.pop("w_compat", None)
    rank_kwargs.pop("w_tm", None)
    label = "uniprot_id" if "uniprot_id" in candidates_df.columns else candidates_df.columns[0]

    rows, baseline, previous = [], None, None
    for w_tm in np.linspace(0.0, 1.0, n_steps):
        # both-zero weights are invalid, so the endpoints lean fully on one objective
        ranked = rank(candidates_df, w_compat=max(1.0 - w_tm, 1e-9), w_tm=max(w_tm, 1e-9),
                      **rank_kwargs)
        top = ranked[ranked["tier"] == "in_domain"].head(k)
        selection = set(top[label])
        baseline = selection if baseline is None else baseline
        rows.append({
            "w_tm": round(float(w_tm), 4),
            "w_compat": round(float(1.0 - w_tm), 4),
            "top_1": top[label].iloc[0] if len(top) else None,
            "mean_predicted_tm": top["predicted_tm"].mean() if len(top) else np.nan,
            "mean_compatibility": top["compatibility_score"].mean() if len(top) else np.nan,
            "shared_with_w_tm_0": len(selection & baseline),
            "shared_with_previous": len(selection & previous) if previous is not None else k,
            "top_k": ", ".join(top[label].astype(str)),
        })
        previous = selection
    return pd.DataFrame(rows)
