import numpy as np
import pandas as pd
import pytest

from src.component5_optimization.optimize import (
    COVERAGE_COL, min_max_normalize, pareto_fronts, rank, weight_sensitivity,
)


def candidates(rows, coverage=True):
    """rows: (uniprot_id, compatibility_score, predicted_tm)."""
    df = pd.DataFrame(rows, columns=["uniprot_id", "compatibility_score", "predicted_tm"])
    return df.assign(similarity_score=1.0, **{COVERAGE_COL: coverage})


# --- normalization ---

def test_min_max_normalize():
    assert min_max_normalize(pd.Series([1.0, 2.0, 3.0])).tolist() == [0.0, 0.5, 1.0]
    # a constant objective cannot order anything, so it contributes neutrally
    assert min_max_normalize(pd.Series([5.0, 5.0])).tolist() == [0.5, 0.5]
    assert min_max_normalize(pd.Series([np.nan, np.nan])).tolist() == [0.0, 0.0]
    # NaN sinks to the bottom rather than dropping out
    assert min_max_normalize(pd.Series([1.0, np.nan, 3.0])).tolist() == [0.0, 0.0, 1.0]


# --- dominance ---

def test_dominating_candidate_ranks_first():
    df = candidates([("BEST", 0.9, 80.0), ("MID", 0.5, 60.0), ("WORST", 0.1, 40.0)])
    for method in ("weighted", "pareto"):
        out = rank(df, method=method)
        assert out.iloc[0]["uniprot_id"] == "BEST"
        assert out["rank"].tolist() == [1, 2, 3]


def test_pareto_front_recovered_exactly():
    # A, B, C trade off (none dominates another); D is dominated by all three.
    df = candidates([
        ("A", 0.9, 40.0),   # best compatibility, worst Tm
        ("B", 0.6, 60.0),   # middle on both
        ("C", 0.3, 80.0),   # worst compatibility, best Tm
        ("D", 0.2, 35.0),   # dominated by A, B and C
    ])
    out = rank(df, method="pareto").set_index("uniprot_id")
    assert out.loc[["A", "B", "C"], "pareto_front"].tolist() == [1, 1, 1]
    assert out.loc["D", "pareto_front"] == 2

    front1 = out[out["pareto_front"] == 1]
    values = front1[["compatibility_score", "predicted_tm"]].to_numpy()
    for i, p in enumerate(values):      # no front member dominates another
        for j, q in enumerate(values):
            if i != j:
                assert not ((p >= q).all() and (p > q).any())


def test_pareto_fronts_handles_duplicates_and_empty():
    # identical points never dominate each other, so they share a front
    assert pareto_fronts(np.array([[1.0, 1.0], [1.0, 1.0]])).tolist() == [1, 1]
    assert pareto_fronts(np.zeros((0, 2))).tolist() == []
    # a chain: each point dominated by the one above it
    chain = np.array([[3.0, 3.0], [2.0, 2.0], [1.0, 1.0]])
    assert pareto_fronts(chain).tolist() == [1, 2, 3]


# --- normalization makes Tm matter ---

def test_normalization_lets_narrow_tm_range_change_the_ranking():
    """Tm spans 4 C while compatibility spans 0.4 — on raw values Tm would decide
    everything; after normalization the weights decide."""
    df = candidates([("HIGH_COMPAT", 0.60, 50.0), ("HIGH_TM", 0.20, 54.0)])

    assert rank(df, w_compat=1.0, w_tm=0.0).iloc[0]["uniprot_id"] == "HIGH_COMPAT"
    assert rank(df, w_compat=0.0, w_tm=1.0).iloc[0]["uniprot_id"] == "HIGH_TM"
    # the normalized objectives are on the same footing despite the raw scales
    out = rank(df, w_compat=0.5, w_tm=0.5)
    assert out["objective_score"].round(6).nunique() == 1


def test_raw_sum_would_be_dominated_by_tm():
    """Guard against someone removing normalization: the raw-sum ordering differs."""
    df = candidates([("HIGH_COMPAT", 0.60, 50.0), ("HIGH_TM", 0.20, 54.0)])
    raw_winner = df.assign(raw=df["compatibility_score"] + df["predicted_tm"]) \
                   .sort_values("raw", ascending=False).iloc[0]["uniprot_id"]
    assert raw_winner == "HIGH_TM"
    assert rank(df, w_compat=0.9, w_tm=0.1).iloc[0]["uniprot_id"] == "HIGH_COMPAT"


def test_weights_are_normalized_to_sum_one():
    df = candidates([("A", 0.9, 40.0), ("B", 0.3, 80.0)])
    assert rank(df, w_compat=1.0, w_tm=1.0)["objective_score"].tolist() == \
           rank(df, w_compat=0.5, w_tm=0.5)["objective_score"].tolist()
    assert rank(df, w_compat=4.0, w_tm=1.0)["uniprot_id"].tolist() == \
           rank(df, w_compat=0.8, w_tm=0.2)["uniprot_id"].tolist()


# --- cap ---

def test_top_n_caps_by_compatibility():
    df = candidates([(f"P{i}", i / 10, 50.0 + i) for i in range(10)])
    out = rank(df, top_n=3)
    assert len(out) == 3
    assert set(out["uniprot_id"]) == {"P9", "P8", "P7"}   # the three best compatibilities


def test_top_n_caps_each_tier_independently():
    df = pd.concat([candidates([(f"IN{i}", 0.9 - i / 100, 60.0) for i in range(5)], True),
                    candidates([(f"OUT{i}", 0.95, 60.0) for i in range(5)], False)])
    out = rank(df, top_n=2, ood_policy="separate")
    assert (out["tier"] == "in_domain").sum() == 2
    assert (out["tier"] == "out_of_domain").sum() == 2
    # high-compatibility OOD rows never displace in-domain ones
    assert out.iloc[0]["tier"] == "in_domain"


def test_top_n_none_keeps_everything():
    df = candidates([(f"P{i}", i / 10, 50.0) for i in range(8)])
    assert len(rank(df, top_n=None)) == 8


# --- ood policies ---

@pytest.fixture
def mixed_coverage():
    return pd.concat([
        candidates([("IN_A", 0.80, 70.0), ("IN_B", 0.40, 50.0)], True),
        candidates([("OOD_A", 0.95, 90.0), ("OOD_B", 0.10, 45.0)], False),
    ], ignore_index=True)


def test_ood_separate_puts_flagged_candidates_below(mixed_coverage):
    out = rank(mixed_coverage, ood_policy="separate")
    assert out["tier"].tolist() == ["in_domain", "in_domain", "out_of_domain", "out_of_domain"]
    # OOD_A beats every in-domain candidate on both objectives but still ranks below them
    assert out.iloc[0]["uniprot_id"] == "IN_A"
    assert out[out["tier"] == "out_of_domain"]["rank"].min() > \
           out[out["tier"] == "in_domain"]["rank"].max()


def test_ood_exclude_drops_flagged(mixed_coverage):
    out = rank(mixed_coverage, ood_policy="exclude")
    assert set(out["uniprot_id"]) == {"IN_A", "IN_B"}
    assert (out["tier"] == "in_domain").all()


def test_ood_exclude_applies_before_the_cap(mixed_coverage):
    """Excluding first means a top_n=2 run still returns 2 usable candidates."""
    out = rank(mixed_coverage, ood_policy="exclude", top_n=2)
    assert len(out) == 2 and set(out["uniprot_id"]) == {"IN_A", "IN_B"}


def test_ood_include_ranks_together(mixed_coverage):
    out = rank(mixed_coverage, ood_policy="include")
    assert len(out) == 4
    assert out.iloc[0]["uniprot_id"] == "OOD_A"      # now free to win
    assert (out["tier"] == "in_domain").all()        # one undifferentiated tier


def test_include_works_without_a_coverage_column():
    df = candidates([("A", 0.9, 70.0)]).drop(columns=COVERAGE_COL)
    assert len(rank(df, ood_policy="include")) == 1


def test_separate_and_exclude_require_the_coverage_column():
    df = candidates([("A", 0.9, 70.0)]).drop(columns=COVERAGE_COL)
    for policy in ("separate", "exclude"):
        with pytest.raises(ValueError, match="coverage column"):
            rank(df, ood_policy=policy)


def test_coverage_column_is_carried_into_the_output(mixed_coverage):
    out = rank(mixed_coverage, ood_policy="separate")
    assert COVERAGE_COL in out.columns
    assert out.set_index("uniprot_id").loc["OOD_A", COVERAGE_COL] == False  # noqa: E712


def test_custom_coverage_column_name():
    df = candidates([("A", 0.9, 70.0), ("B", 0.5, 60.0)]).rename(
        columns={COVERAGE_COL: "reactzyme_covered"})
    out = rank(df, coverage_col="reactzyme_covered")
    assert len(out) == 2 and (out["tier"] == "in_domain").all()


def test_missing_coverage_values_count_as_out_of_domain():
    df = candidates([("A", 0.9, 70.0), ("B", 0.5, 60.0)])
    df[COVERAGE_COL] = pd.Series([True, None], dtype=object)
    out = rank(df, ood_policy="separate")
    assert out.set_index("uniprot_id").loc["B", "tier"] == "out_of_domain"


# --- edge cases ---

def test_empty_input():
    df = candidates([])
    for method in ("weighted", "pareto"):
        out = rank(df, method=method)
        assert out.empty
        for column in ("objective_score", "rank", "tier", "norm_compatibility", "norm_tm"):
            assert column in out.columns
        assert ("pareto_front" in out.columns) == (method == "pareto")


def test_all_candidates_out_of_domain_returns_only_the_flagged_tier():
    df = candidates([("A", 0.9, 70.0)], coverage=False)
    assert rank(df, ood_policy="separate")["tier"].tolist() == ["out_of_domain"]
    assert rank(df, ood_policy="exclude").empty


def test_nan_objectives_sink_but_are_kept():
    df = candidates([("GOOD", 0.9, 70.0), ("NO_TM", 0.8, np.nan)])
    out = rank(df, w_compat=0.5, w_tm=0.5)
    assert out.iloc[-1]["uniprot_id"] == "NO_TM"
    assert len(out) == 2


@pytest.mark.parametrize("kwargs, match", [
    ({"method": "greedy"}, "unknown method"),
    ({"ood_policy": "ignore"}, "unknown ood_policy"),
    ({"w_compat": -1.0}, "non-negative"),
    ({"w_compat": 0.0, "w_tm": 0.0}, "cannot both be zero"),
])
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        rank(candidates([("A", 0.5, 60.0)]), **kwargs)


def test_missing_objective_columns():
    df = candidates([("A", 0.5, 60.0)]).drop(columns="predicted_tm")
    with pytest.raises(ValueError, match="add_property"):
        rank(df)


def test_ranking_is_deterministic():
    df = candidates([(f"P{i}", 0.5, 60.0) for i in range(6)])   # all tied
    assert rank(df)["uniprot_id"].tolist() == rank(df)["uniprot_id"].tolist()


# --- weight sensitivity ---

def test_weight_sensitivity_sweep():
    df = candidates([("COMPAT_KING", 0.95, 45.0), ("TM_KING", 0.30, 85.0),
                     ("MIDDLE", 0.60, 65.0), ("LOSER", 0.10, 40.0)])
    sweep = weight_sensitivity(df, k=2, n_steps=5)
    assert len(sweep) == 5
    assert sweep["w_tm"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert (sweep["w_compat"] + sweep["w_tm"]).round(6).eq(1.0).all()
    # the extremes pick different winners, so the weight genuinely matters here
    assert sweep.iloc[0]["top_1"] == "COMPAT_KING"
    assert sweep.iloc[-1]["top_1"] == "TM_KING"
    # leaning on Tm raises the mean Tm of the selection
    assert sweep.iloc[-1]["mean_predicted_tm"] > sweep.iloc[0]["mean_predicted_tm"]
    assert sweep["shared_with_w_tm_0"].iloc[0] == 2


def test_weight_sensitivity_flags_an_insensitive_selection():
    """When one candidate dominates, the sweep should show the pick never moving."""
    df = candidates([("DOMINANT", 0.99, 90.0), ("A", 0.5, 60.0), ("B", 0.4, 55.0)])
    sweep = weight_sensitivity(df, k=1, n_steps=5)
    assert sweep["top_1"].nunique() == 1
    assert (sweep["shared_with_previous"] == 1).all()


def test_weight_sensitivity_passes_through_rank_kwargs():
    df = pd.concat([candidates([("IN", 0.5, 60.0)], True),
                    candidates([("OUT", 0.99, 99.0)], False)], ignore_index=True)
    sweep = weight_sensitivity(df, k=5, n_steps=3, ood_policy="exclude")
    assert all("OUT" not in row for row in sweep["top_k"])
