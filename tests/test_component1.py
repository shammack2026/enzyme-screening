import pytest

from src.component1_classification.classify import classify_reaction

# Cofactors written as Rhea does (pH 7.3 major microspecies, deprotonated phosphates).
NAD = ("NC(=O)c1ccc[n+](c1)[C@@H]1O[C@H](COP([O-])(=O)OP([O-])(=O)OC[C@H]2O[C@H]"
       "([C@H](O)[C@@H]2O)n2cnc3c(N)ncnc23)[C@@H](O)[C@H]1O")
NADH = ("NC(=O)C1=CN(C=CC1)[C@@H]1O[C@H](COP([O-])(=O)OP([O-])(=O)OC[C@H]2O[C@H]"
        "([C@H](O)[C@@H]2O)n2cnc3c(N)ncnc23)[C@@H](O)[C@H]1O")
H, H2O, CO2, O2 = "[H+]", "O", "O=C=O", "O=O"

PYRUVATE = "CC(=O)C([O-])=O"
LACTATE = "CC(O)C([O-])=O"
MALATE = "[O-]C(=O)CC(O)C([O-])=O"
FUMARATE = "[O-]C(=O)/C=C/C([O-])=O"


@pytest.mark.parametrize("reactants, products, expected", [
    # participant-based (balanced, Rhea-style)
    pytest.param(["CCO", NAD], ["CC=O", NADH, H], ["oxidation"], id="alcohol dehydrogenase"),
    pytest.param([PYRUVATE, NADH, H], [LACTATE, NAD], ["reduction"], id="lactate dehydrogenase"),
    pytest.param([PYRUVATE, H], ["CC=O", CO2], ["decarboxylation"], id="pyruvate decarboxylase"),
    pytest.param(["CCOC(C)=O", H2O], ["CC([O-])=O", "CCO", H], ["hydrolysis"], id="esterase"),
    pytest.param([MALATE, NAD], [PYRUVATE, CO2, NADH], ["oxidation", "decarboxylation"],
                 id="malic enzyme (oxidative decarboxylation)"),
    pytest.param(["Cc1ccccc1", O2, NADH, H], ["OCc1ccccc1", NAD, H2O], ["oxidation"],
                 id="monooxygenase"),
    # fallback (no participants given)
    pytest.param(["CCO"], ["CC=O"], ["oxidation"], id="fallback oxidation"),
    pytest.param(["CC(C)=O"], ["CC(C)O"], ["reduction"], id="fallback reduction"),
    pytest.param(["CC(=O)C(=O)O"], ["CC=O"], ["decarboxylation"], id="fallback decarboxylation"),
    pytest.param(["CCOC(C)=O"], ["CC(=O)O", "CCO"], ["hydrolysis"], id="fallback ester hydrolysis"),
    pytest.param(["CC(=O)NC"], ["CC(=O)O", "CN"], ["hydrolysis"], id="fallback amide hydrolysis"),
    # negatives: water consumed but nothing cleaved
    pytest.param([FUMARATE, H2O], [MALATE], [], id="fumarase (hydration, not hydrolysis)"),
    pytest.param(["CC=O", NAD, H2O], ["CC([O-])=O", NADH, H, H], ["oxidation"],
                 id="aldehyde dehydrogenase"),
])
def test_known_reactions(reactants, products, expected):
    assert classify_reaction(reactants, products)["reaction_classes"] == expected


def test_features():
    features = classify_reaction([MALATE, NAD], [PYRUVATE, CO2, NADH])["features"]
    assert features["atom_delta"] == {}  # balanced
    assert features["participants"]["reactants"] == {"NAD+": 1}
    assert features["participants"]["products"] == {"CO2": 1, "NADH": 1}
    assert features["fragment_counts"] == {
        "reactants": 2, "products": 3, "core_reactants": 1, "core_products": 1,
    }
    assert features["functional_groups"]["carboxylic_acid"]["delta"] == -1
    assert features["functional_groups"]["hydroxyl"]["delta"] == -1
    assert features["functional_groups"]["carbonyl"]["delta"] == 1
    assert set(features["evidence"]) == {"oxidation", "decarboxylation"}


def test_participant_matching_ignores_protonation():
    neutral_nadh = NADH.replace("P([O-])", "P(O)")
    features = classify_reaction(["CC(C)=O", neutral_nadh], ["CC(C)O", NAD])["features"]
    assert features["participants"]["reactants"] == {"NADH": 1}


def test_invalid_smiles():
    with pytest.raises(ValueError):
        classify_reaction(["not a smiles"], ["CC"])
