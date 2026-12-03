"""opv_tools.py: four REAL tools the local model can call, over Kyle's OPV molecule list.

DATA: ~/llm/data/molecule_summary_with_ids.csv, Kyle's summary, version 3 (2026-12-02).
4,023 rows, one per unique structure (counting stereo marks):
    molecule_name
    canonical_smiles_stereo     the full structure, WITH stereo marks (@, / and backslash)   (v3)
    canonical_smiles_nonstereo  the same without stereo marks                (v3)
    n_as_donor, n_as_acceptor   how many pairs in his pair database use it in each role
    primary_role                the role it has most often (Y6: 4 as donor, 4,103 as acceptor -> acceptor)
    role_note                   filled in if Kyle changed the role by hand (none so far)
    donor_ids, acceptor_ids     the pair IDs (not used here)
Version 2 (2026-11-28) had one `canonical_smiles` column instead of the two; it still loads.
Why counts: donor/acceptor is the molecule's job IN A PAIR, not a fixed property. The old
file (classified_opv_database.csv, one "role" each) kept whichever role came first, which
labelled Y6 and L8-BO as donors. It still loads if the summary file is missing.

STEREO MARKS (team decision 8, 2026-12-02): two rows that differ only in stereo marks are
the SAME molecule. v3 still has 37 such groups (75 rows), e.g. EH-IDTBR with 64 and 3
acceptor pairs. When such rows also share a name, they are MERGED here: their pair counts
are added. The stereo-free key is Kyle's canonical_smiles_nonstereo column. It follows the
orchestrator's rule (state.match_smiles) for every molecule but one (PBDTTFTQ-DO, spelled
differently by his RDKit version), and all of it was made by one RDKit, so it is
consistent within the file. We don't recompute it: RDKit rewriting all 4,023 structures
took about 4 minutes on the cluster (some of these molecules are very large), versus
seconds for the whole load without it. v2 and the old file have no such column, so
there the structure text itself is the key (no merging happens).

Repeated names: some names label more than one DIFFERENT structure (e.g. PTB7-Th has 4
rows). A name lookup uses the structure with the MOST pairs (the main one). Rows with no
name (128) are skipped, since the model refers to molecules by name.

DESIGN CHOICE FOR A SMALL MODEL (Om: "optimize well, the model isn't very smart"):
    Every tool takes and returns molecule NAMES ("Y6"), never SMILES. OPV SMILES are
    100+ characters long; a small model copying them from one step to the next would
    make typos. The tools look the structure up themselves.
    Names are matched forgivingly ("y-6", "Y 6" -> "Y6"). When a name is unknown, the
    error lists the closest names, so the model can fix its call on the next step.

Each tool is a plain Python function that returns a dict (sent to the model as JSON).
TOOL_SCHEMAS describes them to the model in OpenAI's "function" format.
"""

import difflib  # finds "closest" strings, for did-you-mean suggestions
import re  # regular expressions, used to normalise names
from pathlib import Path

import pandas as pd  # reads the CSV
from rdkit import Chem, DataStructs, RDLogger  # chemistry toolkit
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")  # hide RDKit's warnings about odd molecules

DATA_DIR = Path.home() / "llm" / "data"
DATA_FILE = DATA_DIR / "molecule_summary_with_ids.csv"  # Kyle's summary with role counts
OLD_DATA_FILE = DATA_DIR / "classified_opv_database.csv"  # fallback: one "role" per row

# Morgan fingerprint = a list of on/off bits, one per small chemical pattern in the
# molecule. Two molecules sharing many bits are structurally similar.
_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _norm(name: str) -> str:
    """Normalise a name for matching: lower case, no spaces, hyphens or underscores."""
    return re.sub(r"[\s\-_]+", "", str(name)).lower()


# Molecules with more atoms than this use RDKit's SIMPLER aromaticity method (see _read).
BIG_MOLECULE_ATOMS = 300


def _read(smiles: str):
    """Turn a SMILES into an RDKit molecule, or None if RDKit can't read it.

    WHY NOT JUST Chem.MolFromSmiles: while reading a molecule, RDKit decides which rings
    are AROMATIC (benzene-like, with shared electrons). Its default method tries combinations
    of rings, and for a few huge molecules with big fused ring systems that explodes:
    FTPDI3 (522 atoms) took 210 s on the cluster, out of a 225 s load for all 4,023
    (measured 2026-12-02). For molecules over BIG_MOLECULE_ATOMS atoms (10 in Kyle's v3
    file) we use RDKit's simpler "MDL" aromaticity method instead (0.01 s for FTPDI3).
    All other molecules are read exactly as before, so their answers don't change. For the
    big ones, aromatic-ring counts and fingerprints may differ slightly from the default.
    """
    mol = Chem.MolFromSmiles(smiles, sanitize=False)  # read the text only: instant
    if mol is None:
        return None
    if mol.GetNumAtoms() <= BIG_MOLECULE_ATOMS:
        return Chem.MolFromSmiles(smiles)  # normal molecule: RDKit's standard full reading
    try:
        flags = Chem.SanitizeFlags
        # Every standard check EXCEPT the slow aromaticity step, then the simpler method.
        Chem.SanitizeMol(mol, flags.SANITIZE_ALL ^ flags.SANITIZE_SETAROMATICITY)
        Chem.SetAromaticity(mol, Chem.AromaticityModel.AROMATICITY_MDL)
    except Exception:  # RDKit raises (rather than returning None) when a check fails
        return None
    return mol


def _pairs(entry: dict) -> int:
    """How many pairs use this molecule in total (0 for the old file, which has no counts)."""
    return (entry["pairs_as_donor"] or 0) + (entry["pairs_as_acceptor"] or 0)


def _load(path: Path = None):
    """Read the CSV once and prepare one entry per name (see the module docstring).

    Each entry: name, role (the primary role), pairs_as_donor, pairs_as_acceptor (None with
    the old file), mol (RDKit molecule), fp (fingerprint), entries (how many DIFFERENT
    structures carry this name, after merging rows that differ only in stereo marks).
    """
    path = path or (DATA_FILE if DATA_FILE.exists() else OLD_DATA_FILE)
    df = pd.read_csv(path)
    has_counts = "primary_role" in df.columns  # summary file (counts) or old file (one role)
    # v3 has the full structure in canonical_smiles_stereo; v2 and the old file call it canonical_smiles.
    smiles_col = "canonical_smiles_stereo" if "canonical_smiles_stereo" in df.columns else "canonical_smiles"
    # The stereo-free matching key: Kyle's v3 column, or (older files) the structure text itself.
    key_col = "canonical_smiles_nonstereo" if "canonical_smiles_nonstereo" in df.columns else smiles_col
    # normalised name -> {stereo-free SMILES -> entry}: every distinct structure with that name
    structures: dict[str, dict[str, dict]] = {}
    for row in df.to_dict("records"):  # one dictionary per row: {"molecule_name": ..., ...}
        name = row["molecule_name"]
        if pd.isna(name) or not str(name).strip():
            continue  # no name: the model can't refer to it
        mol = _read(str(row[smiles_col]))
        if mol is None:
            continue  # skip rows RDKit can't read
        if has_counts:
            # The counts are stored as 4.0 etc.; a blank cell reads as NaN, which counts as 0.
            n_d, n_a = (0 if pd.isna(row[c]) else int(row[c]) for c in ("n_as_donor", "n_as_acceptor"))
            entry = {"role": row["primary_role"], "pairs_as_donor": n_d, "pairs_as_acceptor": n_a}
        else:
            entry = {"role": row["role"], "pairs_as_donor": None, "pairs_as_acceptor": None}
        # The stereo-free key (decision 8); see the module docstring for why it's read, not computed.
        match = str(row[key_col])
        same_name = structures.setdefault(_norm(name), {})  # setdefault: get it, or add {} first
        earlier = same_name.get(match)
        if earlier is not None:
            # Same name, same molecule apart from stereo marks: merge by adding the counts.
            # (In v3 merged rows never disagree on primary_role, so the first row's role is kept.)
            if has_counts:
                earlier["pairs_as_donor"] += n_d
                earlier["pairs_as_acceptor"] += n_a
            continue
        entry.update({"name": str(name).strip(), "mol": mol, "fp": _FP_GEN.GetFingerprint(mol)})
        same_name[match] = entry
    entries = {}  # normalised name -> the entry the tools use
    for key, by_structure in structures.items():
        # The structure used in the most pairs is "the" molecule for this name. max() keeps the
        # FIRST of equal ones, so with the old file (no counts) the first row wins, as before.
        main = max(by_structure.values(), key=_pairs)
        main["entries"] = len(by_structure)
        entries[key] = main
    return entries


MOLECULES = _load()  # loaded when the file is imported (a few seconds; see _read for why not 4 min)


class ToolError(Exception):
    """A problem the MODEL can fix (bad name, bad argument). Sent back to it with a hint."""


def _get(name: str) -> dict:
    """Find a molecule by name, or raise ToolError with the closest names as suggestions."""
    entry = MOLECULES.get(_norm(name))
    if entry is None:
        close = difflib.get_close_matches(_norm(name), MOLECULES.keys(), n=5, cutoff=0.6)
        raise ToolError(f"No molecule named '{name}'. Closest names: "
                        f"{[MOLECULES[k]['name'] for k in close] or 'none'}")
    return entry


# ---------------------------------------------------------------------------
# The four tools
# ---------------------------------------------------------------------------

def find_molecule(name: str) -> dict:
    """Look a molecule up: its exact name, usual role, how often it's used in each role, and size."""
    m = _get(name)
    result = {"name": m["name"], "role": m["role"]}
    if m["pairs_as_donor"] is not None:  # new file: say how the role was decided
        result.update(pairs_as_donor=m["pairs_as_donor"], pairs_as_acceptor=m["pairs_as_acceptor"])
    # entries_with_this_name: how many DIFFERENT structures share this name (1 = unambiguous)
    result.update(heavy_atoms=m["mol"].GetNumHeavyAtoms(), entries_with_this_name=m["entries"])
    return result


def most_similar(name: str, role: str = "any", k: int = 3) -> dict:
    """The k molecules most similar in structure to `name` (Tanimoto similarity, 0..1)."""
    m = _get(name)
    if role not in ("donor", "acceptor", "any"):
        raise ToolError("role must be 'donor', 'acceptor' or 'any'")
    k = max(1, min(int(k), 10))  # keep answers short: 1..10
    pool = [e for e in MOLECULES.values()
            if e is not m and (role == "any" or e["role"] == role)]
    sims = DataStructs.BulkTanimotoSimilarity(m["fp"], [e["fp"] for e in pool])
    best = sorted(zip(sims, pool), key=lambda pair: -pair[0])[:k]
    return {"query": m["name"], "role_filter": role,
            "results": [{"name": e["name"], "role": e["role"], "similarity": round(s, 3)}
                        for s, e in best]}


def properties(name: str) -> dict:
    """Basic computed properties of one molecule (from its structure, via RDKit)."""
    m = _get(name)
    mol = m["mol"]
    count = lambda symbol: sum(1 for a in mol.GetAtoms() if a.GetSymbol() == symbol)
    return {"name": m["name"], "role": m["role"],
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "molecular_weight": round(Descriptors.MolWt(mol), 1),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "rings": rdMolDescriptors.CalcNumRings(mol),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "atom_counts": {s: count(s) for s in ("S", "N", "O", "F", "Cl")}}


def compare(name_a: str, name_b: str) -> dict:
    """Compare two molecules: structural similarity and molecular weights."""
    a, b = _get(name_a), _get(name_b)
    mw_a, mw_b = Descriptors.MolWt(a["mol"]), Descriptors.MolWt(b["mol"])
    return {"a": a["name"], "b": b["name"], "roles": [a["role"], b["role"]],
            "similarity": round(DataStructs.TanimotoSimilarity(a["fp"], b["fp"]), 3),
            "molecular_weights": [round(mw_a, 1), round(mw_b, 1)],
            "weight_difference": round(abs(mw_a - mw_b), 1)}


# Name -> Python function, so the agent can run whatever tool the model names.
TOOLS = {"find_molecule": find_molecule, "most_similar": most_similar,
         "properties": properties, "compare": compare}

_NAME = {"type": "string", "description": "molecule name, e.g. 'Y6' (never SMILES)"}

# What the model sees: each tool's name, purpose and arguments (OpenAI "function" format).
# Short, plain descriptions; small models do better with fewer, clearer words.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "find_molecule",
        "description": "Look up a molecule in the OPV database by name. Returns its exact name, usual role (donor or acceptor), how many pairs use it as donor and as acceptor, and its size.",
        "parameters": {"type": "object", "properties": {"name": _NAME}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "most_similar",
        "description": "Find the molecules most similar in structure to a given molecule. Optionally only donors or only acceptors.",
        "parameters": {"type": "object", "properties": {
            "name": _NAME,
            "role": {"type": "string", "enum": ["donor", "acceptor", "any"], "description": "which molecules to search"},
            "k": {"type": "integer", "minimum": 1, "maximum": 10, "description": "how many results"}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "properties",
        "description": "Computed properties of one molecule: formula, molecular weight, heavy atoms, rings, aromatic rings, rotatable bonds, and counts of S, N, O, F, Cl atoms.",
        "parameters": {"type": "object", "properties": {"name": _NAME}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "compare",
        "description": "Compare two molecules: structural similarity (0 to 1) and their molecular weights.",
        "parameters": {"type": "object", "properties": {"name_a": _NAME, "name_b": _NAME},
                       "required": ["name_a", "name_b"]}}},
]
