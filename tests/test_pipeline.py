import pandas as pd
import pytest

from src import pipeline
from src.component2_similarity.build_index import INDEX_PATH
from src.component3_compatibility.train import MODEL_PATH as C3_MODEL_PATH
from src.component4_property.train import MODEL_PATH as C4_MODEL_PATH
from src.pipeline import (
    EXAMPLE_PRODUCTS, EXAMPLE_REACTANTS, PipelineResult, check_artifacts, format_summary,
    run_pipeline,
)

SEQ = "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPF"


@pytest.fixture
def fakes(monkeypatch):
    """Replace all five components with fakes that record the call order and accumulate
    columns exactly as the real ones do, so the orchestrator is tested on its own."""
    calls = []

    def fake_classify(reactants, products):
        calls.append("C1")
        return {"reaction_classes": ["hydrolysis"], "features": {"atom_delta": {}}}

    def fake_generate(reactants, products, top_k=50):
        calls.append(f"C2.generate(top_k={top_k})")
        return pd.DataFrame({"uniprot_id": ["P1", "P2"], "source_rhea_id": [1, 2],
                             "similarity_score": [1.0, 0.5]})

    def fake_sequences(df, source=None):
        calls.append(f"C2.sequences(source={'given' if source else 'default'})")
        return df.assign(sequence=[SEQ, SEQ[:40]])

    def fake_compatibility(reactants, products, df):
        calls.append("C3")
        assert "sequence" in df.columns, "C3 must run after sequences are attached"
        return df.assign(compatibility_score=[0.8, 0.4], in_domain=[True, False])

    def fake_property(df):
        calls.append("C4")
        assert "compatibility_score" in df.columns, "C4 must run after C3"
        return df.assign(predicted_tm=[60.0, 75.0])

    def fake_rank(df, **kwargs):
        calls.append(f"C5(method={kwargs.get('method')}, ood={kwargs.get('ood_policy')})")
        assert "predicted_tm" in df.columns, "C5 must run after C4"
        return df.assign(norm_compatibility=[1.0, 0.0], norm_tm=[0.0, 1.0],
                         objective_score=[0.5, 0.5], tier=["in_domain", "out_of_domain"],
                         rank=[1, 2])

    monkeypatch.setattr(pipeline, "classify_reaction", fake_classify)
    monkeypatch.setattr(pipeline, "generate_candidates", fake_generate)
    monkeypatch.setattr(pipeline, "add_sequences", fake_sequences)
    monkeypatch.setattr(pipeline, "add_compatibility", fake_compatibility)
    monkeypatch.setattr(pipeline, "add_property", fake_property)
    monkeypatch.setattr(pipeline, "rank", fake_rank)
    return calls


def test_components_run_in_contract_order(fakes):
    run_pipeline(["CC"], ["CCO"], skip_artifact_check=True)
    assert [c.split("(")[0] for c in fakes] == [
        "C1", "C2.generate", "C2.sequences", "C3", "C4", "C5"]


def test_table_accumulates_the_data_contract_columns(fakes):
    result = run_pipeline(["CC"], ["CCO"], skip_artifact_check=True)
    for column in ("uniprot_id", "source_rhea_id", "similarity_score",   # C2
                   "sequence",                                            # C2
                   "compatibility_score", "in_domain",                    # C3
                   "predicted_tm",                                        # C4
                   "objective_score", "tier", "rank"):                    # C5
        assert column in result.ranked.columns, column
    assert result.ranked["uniprot_id"].tolist() == ["P1", "P2"]


def test_result_fields_and_tuple_unpacking(fakes):
    result = run_pipeline(["CC"], ["CCO"], skip_artifact_check=True)
    assert isinstance(result, PipelineResult)
    assert result.reaction_classes == ["hydrolysis"]
    assert result.features == {"atom_delta": {}}
    assert result.n_retrieved == 2
    assert result.n_out_of_domain == 1          # P2 was flagged
    ranked, classes, features, retrieved, ood = result
    assert classes == ["hydrolysis"] and retrieved == 2 and ood == 1
    assert ranked is result.ranked and features == result.features


def test_options_are_passed_through(fakes):
    run_pipeline(["CC"], ["CCO"], top_k=7, method="pareto", ood_policy="include",
                 skip_artifact_check=True)
    assert "C2.generate(top_k=7)" in fakes
    assert "C5(method=pareto, ood=include)" in fakes


def test_sequence_source_is_passed_through(fakes):
    run_pipeline(["CC"], ["CCO"], sequence_source=lambda accs: {}, skip_artifact_check=True)
    assert "C2.sequences(source=given)" in fakes
    run_pipeline(["CC"], ["CCO"], skip_artifact_check=True)
    assert "C2.sequences(source=default)" in fakes


def test_c1_label_does_not_filter_candidates(monkeypatch, fakes):
    """C1 is informational: a nonsense label must not change what C2 retrieves."""
    baseline = run_pipeline(["CC"], ["CCO"], skip_artifact_check=True)
    monkeypatch.setattr(pipeline, "classify_reaction",
                        lambda r, p: {"reaction_classes": [], "features": {}})
    nonsense = run_pipeline(["CC"], ["CCO"], skip_artifact_check=True)
    assert nonsense.reaction_classes == []
    assert nonsense.ranked["uniprot_id"].tolist() == baseline.ranked["uniprot_id"].tolist()
    assert nonsense.n_retrieved == baseline.n_retrieved


# --- artifact checking ---

def test_check_artifacts_names_the_missing_build_step(tmp_path):
    missing = tmp_path / "component2_index.npz"
    with pytest.raises(FileNotFoundError) as excinfo:
        check_artifacts([(missing, "python -m src.component2_similarity.build_index")])
    message = str(excinfo.value)
    assert str(missing) in message
    assert "python -m src.component2_similarity.build_index" in message


def test_check_artifacts_passes_when_present(tmp_path):
    present = tmp_path / "model.pkl"
    present.write_bytes(b"")
    assert check_artifacts([(present, "irrelevant")]) is None


def test_missing_artifact_fails_before_any_component_runs(monkeypatch, fakes, tmp_path):
    monkeypatch.setattr(pipeline, "REQUIRED_ARTIFACTS",
                        ((tmp_path / "absent.npz", "build it"),))
    with pytest.raises(FileNotFoundError):
        run_pipeline(["CC"], ["CCO"])
    assert fakes == [], "no component should run when an artifact is missing"


# --- summary rendering ---

def test_format_summary(fakes):
    text = format_summary(run_pipeline(["CC"], ["CCO"], skip_artifact_check=True), show=2)
    assert "hydrolysis" in text
    assert "2 retrieved, 1 flagged out-of-domain" in text
    assert "P1" in text and "P2" in text
    assert "out_of_domain" in text


def test_format_summary_handles_no_classes_and_empty_table():
    empty = pd.DataFrame(columns=["uniprot_id", "compatibility_score", "predicted_tm",
                                  "objective_score", "tier", "rank"])
    text = format_summary(PipelineResult(empty, [], {}, 0, 0))
    assert "none detected" in text and "no candidates to rank" in text


def test_format_summary_tolerates_missing_scores(fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "add_property",
                        lambda df: df.assign(predicted_tm=[60.0, float("nan")]))
    text = format_summary(run_pipeline(["CC"], ["CCO"], skip_artifact_check=True))
    assert "n/a" in text


# --- real end-to-end ---

ARTIFACTS_PRESENT = all(p.exists() for p in (INDEX_PATH, C3_MODEL_PATH, C4_MODEL_PATH))


@pytest.mark.skipif(not ARTIFACTS_PRESENT, reason="pipeline artifacts not built")
def test_real_end_to_end_on_the_example_reaction():
    """All five components on real artifacts. Sequence fetching is stubbed so the test
    stays offline; everything else is the real code path."""
    result = run_pipeline(EXAMPLE_REACTANTS, EXAMPLE_PRODUCTS, top_k=1,
                          sequence_source=lambda accessions: {a: SEQ for a in accessions})
    assert result.reaction_classes == ["hydrolysis"]
    assert result.n_retrieved >= 1
    assert not result.ranked.empty
    assert result.ranked["rank"].tolist() == list(range(1, len(result.ranked) + 1))
    assert result.ranked["compatibility_score"].between(0, 1).all()
    assert result.ranked["predicted_tm"].between(20, 120).all()
    assert set(result.ranked["tier"]) <= {"in_domain", "out_of_domain"}
    # P95896 is RHEA:10000's own annotated enzyme, so top_k=1 must retrieve it
    assert "P95896" in set(result.ranked["uniprot_id"])
