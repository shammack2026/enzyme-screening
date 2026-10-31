"""Component 1 — rule-based reaction classification.

classify_reaction(reactant_smiles, product_smiles) -> {"reaction_classes": [...], "features": {...}}

Multi-label over: oxidation, reduction, decarboxylation, hydrolysis.

Each class is detected with a fallback cascade:
  1. Participant signal (reliable): a known small molecule / cofactor is consumed or
     released (CO2, H2O, O2, H2O2, NAD(P)+ / NAD(P)H), matched by InChIKey.
  2. Fallback (fragile): only when none of that class's participants appear at all,
     look at atom-count and functional-group changes on the "core" — every molecule
     that is NOT a known participant (i.e. the substrate(s) and product(s)).

Notes on the core deltas:
  * Rhea writes molecules as their pH 7.3 major microspecies, so raw H counts move
    with protonation. `h_corrected` = H - formal charge is invariant to (de)protonation
    and is what the rules use.
  * Redox fallback uses the degree of reduction γ = Σ valence-electron weights - charge
    (C +4, H +1, O -2, N -3, P +5, S +6, halogens -1). Losing 2 H or gaining 1 O both
    give Δγ = -2, while adding H2O, removing CO2/NH3/phosphate, and protonation all give
    Δγ = 0, so hydrolysis and decarboxylation are not mistaken for redox.
"""

from collections import Counter

from rdkit import Chem
from rdkit.rdBase import BlockLogs

REACTION_CLASSES = ("oxidation", "reduction", "decarboxylation", "hydrolysis")

# Known participants, keyed by full standard InChIKey (from PubChem). Matching uses only
# the first 14-character block (connectivity + H skeleton), which is invariant to
# protonation state and stereo — Rhea's charged NADH and neutral NADH match the same entry.
PARTICIPANT_INCHIKEYS = {
    "CURLTUGMZLYLDI-UHFFFAOYSA-N": "CO2",
    "XLYOFNOQVPJJNP-UHFFFAOYSA-N": "H2O",
    "MYMOFIZGZYHOMD-UHFFFAOYSA-N": "O2",
    "MHAJPDPJQMAIIY-UHFFFAOYSA-N": "H2O2",
    "GPRLSGONYQIRFK-UHFFFAOYSA-N": "H+",
    "BAWFJGJZGIEFAR-NNYOXOHSSA-N": "NAD+",
    "BOPGDPNILDQYTO-NNYOXOHSSA-N": "NADH",
    "XJLXINKUBYWONI-NNYOXOHSSA-N": "NADP+",
    "ACFIXJIJDZMPPO-NNYOXOHSSA-N": "NADPH",
}
_PARTICIPANT_BY_SKELETON = {key[:14]: name for key, name in PARTICIPANT_INCHIKEYS.items()}

# (oxidized, reduced) cofactor pairs
REDOX_COFACTORS = (("NAD+", "NADH"), ("NADP+", "NADPH"))
REDOX_PARTICIPANTS = {"O2", "H2O2"} | {name for pair in REDOX_COFACTORS for name in pair}

FUNCTIONAL_GROUP_SMARTS = {
    # COOH or carboxylate (Rhea uses the deprotonated form)
    "carboxylic_acid": "[CX3](=O)[OX2H1,OX1-]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "amide": "[CX3](=O)[NX3]",
    # alcohol / phenol OH, excluding the OH of acids
    "hydroxyl": "[OX2H1][#6;!$([#6]=[O,S,N])]",
    # aldehyde / ketone (not acid, ester, amide)
    "carbonyl": "[$([CX3H1](=O)[#6]),$([CX3H2]=O),$([CX3H0](=O)([#6])[#6])]",
}
_FUNCTIONAL_GROUPS = {name: Chem.MolFromSmarts(s) for name, s in FUNCTIONAL_GROUP_SMARTS.items()}

_REDUCTION_DEGREE_WEIGHTS = {
    "C": 4, "H": 1, "O": -2, "N": -3, "P": 5, "S": 6,
    "F": -1, "Cl": -1, "Br": -1, "I": -1,
}


# --- helpers ---------------------------------------------------------------------------

def _parse_side(smiles_list):
    """Parse SMILES into one Mol per fragment ('A.B' counts as two molecules)."""
    mols = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"could not parse SMILES: {smi!r}")
        mols.extend(Chem.GetMolFrags(mol, asMols=True))
    return mols


def atom_counts(mols):
    """Element counts (explicit H included) plus total formal charge under key 'charge'."""
    counts = Counter()
    for mol in mols:
        for atom in Chem.AddHs(mol).GetAtoms():
            counts[atom.GetSymbol()] += 1
        counts["charge"] += Chem.GetFormalCharge(mol)
    return counts


def atom_delta(reactant_mols, product_mols):
    """Net products - reactants per element (and charge); zero entries dropped."""
    delta = Counter(atom_counts(product_mols))
    delta.subtract(atom_counts(reactant_mols))
    return {k: v for k, v in sorted(delta.items()) if v != 0}


def reduction_degree(counts):
    """Degree of reduction γ; elements without a weight (metals, '*') contribute 0."""
    return sum(_REDUCTION_DEGREE_WEIGHTS.get(el, 0) * n
               for el, n in counts.items() if el != "charge") - counts["charge"]


def identify_participant(mol):
    """Name of the known participant this molecule matches, or None."""
    with BlockLogs():
        key = Chem.MolToInchiKey(mol)  # '' for molecules InChI can't handle (e.g. '*')
    return _PARTICIPANT_BY_SKELETON.get(key[:14]) if key else None


def functional_group_counts(mols):
    return {name: sum(len(mol.GetSubstructMatches(patt)) for mol in mols)
            for name, patt in _FUNCTIONAL_GROUPS.items()}


# --- classifier ------------------------------------------------------------------------

def classify_reaction(reactant_smiles: list[str], product_smiles: list[str]) -> dict:
    reactants = _parse_side(reactant_smiles)
    products = _parse_side(product_smiles)

    r_names = [identify_participant(m) for m in reactants]
    p_names = [identify_participant(m) for m in products]
    r_participants = Counter(n for n in r_names if n)
    p_participants = Counter(n for n in p_names if n)
    net = Counter(p_participants)
    net.subtract(r_participants)  # > 0 released, < 0 consumed
    detected = set(r_participants) | set(p_participants)

    core_r = [m for m, n in zip(reactants, r_names) if n is None]
    core_p = [m for m, n in zip(products, p_names) if n is None]
    r_counts, p_counts = atom_counts(core_r), atom_counts(core_p)
    core_delta = {el: p_counts[el] - r_counts[el] for el in set(r_counts) | set(p_counts)}
    d_c, d_o = core_delta.get("C", 0), core_delta.get("O", 0)
    d_h_corr = core_delta.get("H", 0) - core_delta.get("charge", 0)
    d_gamma = reduction_degree(p_counts) - reduction_degree(r_counts)
    fragments_split = len(core_p) > len(core_r)

    r_fg, p_fg = functional_group_counts(core_r), functional_group_counts(core_p)
    fg_delta = {g: p_fg[g] - r_fg[g] for g in _FUNCTIONAL_GROUPS}
    ester_or_amide_broken = fg_delta["ester"] < 0 or fg_delta["amide"] < 0

    evidence = {}
    have_core = bool(core_r) and bool(core_p)

    # Decarboxylation
    if net["CO2"] > 0:
        evidence["decarboxylation"] = "participant: CO2 released"
    elif "CO2" not in detected and d_c == -1 and d_o == -2 and fg_delta["carboxylic_acid"] < 0:
        evidence["decarboxylation"] = "fallback: core loses CO2 (dC=-1, dO=-2) and a carboxylic acid"

    # Hydrolysis — water consumption alone also fires for hydratases and
    # aldehyde dehydrogenases, so additionally require that the core is cleaved.
    if net["H2O"] < 0 and (fragments_split or ester_or_amide_broken):
        evidence["hydrolysis"] = "participant: H2O consumed and core cleaved"
    elif ("H2O" not in detected and fragments_split and ester_or_amide_broken
          and fg_delta["carboxylic_acid"] > 0 and d_o == 1 and d_h_corr == 2):
        evidence["hydrolysis"] = "fallback: ester/amide -> acid + alcohol/amine (dO=+1, dH=+2)"

    # Oxidation / reduction (of the substrate)
    ox_signals, red_signals = [], []
    for oxidized, reduced in REDOX_COFACTORS:
        if net[oxidized] < 0 and net[reduced] > 0:
            ox_signals.append(f"{oxidized} -> {reduced}")
        if net[reduced] < 0 and net[oxidized] > 0:
            red_signals.append(f"{reduced} -> {oxidized}")
    if net["O2"] < 0:
        ox_signals.append("O2 consumed")
    if net["H2O2"] < 0:
        ox_signals.append("H2O2 consumed")

    if ox_signals:
        evidence["oxidation"] = "participant: " + ", ".join(ox_signals)
    # In monooxygenases NAD(P)H reduces the second O of O2, not the substrate.
    if red_signals and net["O2"] >= 0:
        evidence["reduction"] = "participant: " + ", ".join(red_signals)
    if not detected & REDOX_PARTICIPANTS and have_core:
        if d_gamma <= -2:
            evidence["oxidation"] = f"fallback: core degree of reduction {d_gamma:+d} (loses 2H / gains O)"
        elif d_gamma >= 2:
            evidence["reduction"] = f"fallback: core degree of reduction {d_gamma:+d} (gains 2H / loses O)"

    features = {
        "atom_delta": atom_delta(reactants, products),
        "core_atom_delta": {k: v for k, v in sorted(core_delta.items()) if v != 0},
        "core_h_delta_corrected": d_h_corr,
        "core_reduction_degree_delta": d_gamma,
        "fragment_counts": {
            "reactants": len(reactants),
            "products": len(products),
            "core_reactants": len(core_r),
            "core_products": len(core_p),
        },
        "participants": {
            "reactants": dict(r_participants),
            "products": dict(p_participants),
            "net": {k: v for k, v in net.items() if v != 0},
        },
        "functional_groups": {
            g: {"reactants": r_fg[g], "products": p_fg[g], "delta": fg_delta[g]}
            for g in _FUNCTIONAL_GROUPS
        },
        "evidence": evidence,
    }
    return {
        "reaction_classes": [c for c in REACTION_CLASSES if c in evidence],
        "features": features,
    }
