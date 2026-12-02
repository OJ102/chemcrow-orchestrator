"""chemcrow_tools.py: ChemCrow's own tools, made callable by the local model.

Runs in ~/llm/chemcrow-venv (Python 3.10 + ChemCrow's old LangChain 0.0.275).

WHAT THIS FILE DOES
    ChemCrow's tools are LangChain "BaseTool" classes. Each takes ONE text input
    (usually SMILES) and returns a sentence. This file:
      1. creates the real ChemCrow tool objects (their code does the actual work),
      2. describes each one to the model in the native tool-calling format, and
      3. wraps each call with three helpers for a small model:
           * NAME RESOLUTION: the model passes a molecule NAME ("aspirin", "Y6") or a
             SMILES. Our code turns names into SMILES (Kyle's OPV list first, then
             PubChem), so the model never has to copy 100+-character SMILES.
           * FORMAT CONVERSION IN CODE: tools that need a CAS number (ExplosiveCheck,
             SafetySummary) get one automatically (via ChemCrow's Mol2CAS), instead
             of the model having to chain that step itself.
           * A TIME LIMIT (TOOL_TIMEOUT_S) so a stuck network call can't freeze the agent.

WHICH TOOLS: 25 in all
    REAL (14): 12 of ChemCrow's 19 tools, plus 2 from the ChemCrow paper:
      ModifyMol (SynSpace: synthesizable variants of a molecule; real) and
      Human (ask the user; MOCK in the eval because nobody is there to answer).
    MOCK (7): ChemCrow tools that can't run here. The model still SEES them (with
      ChemCrow's own descriptions), so the eval can test whether it picks them; if
      picked, they return a clearly labelled "[MOCK]" answer, never fake data:
        python_repl       would let the model run any code (unsafe, never executed)
        CustomTool        Om's empty placeholder (TODO description)
        LiteratureSearch  needs an OpenAI API key
        GetMoleculePrice, WebSearch, ReactionPredict, ReactionRetrosynthesis
                          need API keys we don't have (ChemSpace, SerpAPI, IBM RXN)
    OPV (4): our tools over Kyle's molecule list (opv_tools.py).
    Use include_mock=False (agent.py default) for demos, so mock tools aren't offered.

TOOLSETS (small groups, so the small model chooses among a few tools, not 25)
    lookup, analysis, design, reactions, safety, patents_prices, research, code, opv.
    "Human" is in every group. CustomTool is in none (only in "all").

ChemCrow is MIT-licensed (Bran, Cox, Schilter, Baldassari, White & Schwaller).
"""

import concurrent.futures  # to run a tool with a time limit
import functools  # partial(): a function with some arguments pre-filled
import re
from pathlib import Path

from rdkit import Chem

import opv_tools  # our 4 OPV tools and Kyle's molecule list (same folder)
from chemcrow.tools import (ControlChemCheck, ExplosiveCheck, FuncGroups, MolSimilarity,
                            PatentCheck, Query2CAS, Query2SMILES, SafetySummary,
                            SimilarControlChemCheck, SMILES2Name, SMILES2Weight)
from chemcrow.utils import is_cas, pubchem_query2smiles

TOOL_TIMEOUT_S = 90  # seconds one tool call may take
# SafetySummary asks the LLM to summarise ~11 PubChem sections one after another,
# then once more for the final summary, so it needs minutes, not seconds.
SLOW_TOOL_TIMEOUT_S = {"SafetySummary": 360}
MODEL = "qwen3.8-27b"
API_KEY = (Path.home() / "llm" / ".api_key").read_text().strip()


class ToolError(Exception):
    """A problem the model can fix (unknown molecule, bad input). Sent back with a hint."""


# ---------------------------------------------------------------------------
# Helpers: turn what the model wrote into what ChemCrow's tools expect
# ---------------------------------------------------------------------------

def to_smiles(molecule: str) -> str:
    """Name or SMILES -> SMILES. Order: Kyle's OPV list, then valid SMILES, then PubChem."""
    text = str(molecule).strip()
    entry = opv_tools.MOLECULES.get(opv_tools._norm(text))  # 1. an OPV name from Kyle's list
    if entry is not None:
        return Chem.MolToSmiles(entry["mol"])
    if " " not in text and Chem.MolFromSmiles(text) is not None:  # 2. already a SMILES
        return text
    try:  # 3. a common chemical name, looked up in PubChem by ChemCrow's own helper
        smiles = pubchem_query2smiles(text)
        # ChemCrow's helper RETURNS an error sentence (instead of raising) when the
        # lookup fails, so check that the answer really is a molecule.
        if Chem.MolFromSmiles(smiles) is not None:
            return smiles
    except Exception:
        pass
    raise ToolError(f"Couldn't find a structure for '{text}' (not in the OPV list or "
                        f"PubChem). Check the spelling, or give the SMILES.")


def to_cas(molecule: str) -> str:
    """Name/SMILES/CAS -> CAS number (via ChemCrow's Mol2CAS), for tools that need CAS."""
    text = str(molecule).strip()
    if is_cas(text):
        return text
    answer = _TOOL_OBJECTS["Mol2CAS"]._run(text)
    match = re.search(r"\d{2,7}-\d{2}-\d", answer)
    if not match:  # invented/OPV molecules usually have no CAS number
        raise ToolError(f"No CAS number found for '{text}' ({answer.strip()[:120]}). "
                        f"This tool only works for molecules listed in PubChem.")
    return match.group(0)


def _local_llm():
    """A LangChain chat model pointing at OUR vLLM server (SafetySummary writes text with it)."""
    from langchain.chat_models import ChatOpenAI  # ChemCrow's old LangChain
    return ChatOpenAI(model_name=MODEL, temperature=0.7, request_timeout=120,
                      openai_api_key=API_KEY, openai_api_base="http://127.0.0.1:8200/v1",
                      # extra fields passed through to vLLM: no "thinking" for summaries
                      model_kwargs={"chat_template_kwargs": {"enable_thinking": False}})


# The real ChemCrow tool objects. Creating the safety tools downloads a small
# dataset (ClinTox) once per start, so the first start takes a few seconds.
_TOOL_OBJECTS = {
    "Name2SMILES": Query2SMILES(),
    "Mol2CAS": Query2CAS(),
    "SMILES2Name": SMILES2Name(),
    "PatentCheck": PatentCheck(),
    "MolSimilarity": MolSimilarity(),
    "SMILES2Weight": SMILES2Weight(),
    "FunctionalGroups": FuncGroups(),
    "ExplosiveCheck": ExplosiveCheck(),
    "ControlChemCheck": ControlChemCheck(),
    "SimilarityToControlChem": SimilarControlChemCheck(),
    "SafetySummary": SafetySummary(llm=_local_llm()),
}


def _wikipedia(query: str, attempts: int = 3) -> str:
    """LangChain's Wikipedia tool (one of ChemCrow's), created on first use.

    Retried (added 2026-11-28): Wikipedia sometimes sends back a reply that isn't JSON
    (e.g. a brief error page). That fails with json.JSONDecodeError although the query is
    fine; seen in 2-3 of 252 eval runs. Up to 3 attempts, waiting 1 s, then 2 s (the same
    pattern as the orchestrator's retry rules). If all 3 fail, the error reaches the model.
    """
    import json
    import time
    from langchain.agents import load_tools
    tool = load_tools(["wikipedia"])[0]
    for attempt in range(1, attempts + 1):
        try:
            return tool.run(query)
        except json.JSONDecodeError:
            if attempt == attempts:
                raise  # agent.run_tool reports it as "Wikipedia failed: unreadable reply"
            time.sleep(attempt)  # 1 s, then 2 s


def _modify_mol(molecule: str) -> str:
    """ModifyMol (ChemCrow paper): up to 5 synthesizable close variants via SynSpace.

    SynSpace applies known reactions backwards and forwards with purchasable
    building blocks. Works on small molecules; on large OPV cores it usually finds
    nothing (tested 2026-11-10, see orchestrator/docs/progress.md).
    """
    import numpy as np
    from synspace import chemical_space
    np.random.seed(0)  # repeatable variants
    smiles = to_smiles(molecule)
    mols, props = chemical_space(smiles)
    variants = [(Chem.MolToSmiles(m), p.get("similarity", 0.0), p.get("rxn-name", ""))
                for m, p in zip(mols, props) if Chem.MolToSmiles(m) != Chem.CanonSmiles(smiles)]
    if not variants:
        return "No synthesizable variants found (no known reaction fits this molecule)."
    return "Variants (SMILES, similarity, reaction): " + "; ".join(
        f"{s} ({sim:.2f}, {rxn})" for s, sim, rxn in variants[:5])


# MOCK tools: offered to the model in the EVAL only. They never run anything; if the
# model picks one, it gets this clearly labelled answer and the eval records the choice.
MOCK_TOOLS = ["python_repl", "CustomTool", "LiteratureSearch", "GetMoleculePrice",
              "WebSearch", "ReactionPredict", "ReactionRetrosynthesis", "Human"]


def _mock(tool, **kwargs) -> dict:
    """The answer every mock tool gives: honest that nothing ran, so the model carries on."""
    if tool == "Human":
        # Neutral on purpose (changed 2026-11-24): the old reply "use your best judgement"
        # invited the model to guess. A real user who doesn't answer gives no permission.
        return {"result": "[MOCK user reply] No answer from the user.", "mock": True}
    # Fix 2: say clearly that calling again won't help (the baseline model kept retrying).
    # Changed 2026-11-26: it used to add "Use another tool", and the model then tried a
    # look-alike tool (ReactionPredict -> ReactionRetrosynthesis) instead of answering.
    return {"result": f"[MOCK] {tool} is not available in this evaluation (no API key / "
                      f"not executed). Calling it again will not work. Answer with what you "
                      f"have, and say that this tool was unavailable.", "mock": True}


# ---------------------------------------------------------------------------
# What runs for each tool name: (arguments from the model) -> ChemCrow's answer
# ---------------------------------------------------------------------------

_RUNNERS = {
    "Name2SMILES":      lambda name: _TOOL_OBJECTS["Name2SMILES"]._run(name),
    "Mol2CAS":          lambda molecule: _TOOL_OBJECTS["Mol2CAS"]._run(molecule),
    "SMILES2Name":      lambda molecule: _TOOL_OBJECTS["SMILES2Name"]._run(to_smiles(molecule)),
    "PatentCheck":      lambda molecule: _TOOL_OBJECTS["PatentCheck"]._run(to_smiles(molecule)),
    "MolSimilarity":    lambda molecule_a, molecule_b: _TOOL_OBJECTS["MolSimilarity"]._run(
                            f"{to_smiles(molecule_a)}.{to_smiles(molecule_b)}"),
    "SMILES2Weight":    lambda molecule: _TOOL_OBJECTS["SMILES2Weight"]._run(to_smiles(molecule)),
    "FunctionalGroups": lambda molecule: _TOOL_OBJECTS["FunctionalGroups"]._run(to_smiles(molecule)),
    "ExplosiveCheck":   lambda molecule: _TOOL_OBJECTS["ExplosiveCheck"]._run(to_cas(molecule)),
    "ControlChemCheck": lambda molecule: _TOOL_OBJECTS["ControlChemCheck"]._run(to_smiles(molecule)),
    "SimilarityToControlChem": lambda molecule: _TOOL_OBJECTS["SimilarityToControlChem"]._run(to_smiles(molecule)),
    "SafetySummary":    lambda molecule: _TOOL_OBJECTS["SafetySummary"]._run(to_cas(molecule)),
    "Wikipedia":        lambda query: _wikipedia(query),
    "ModifyMol":        lambda molecule: _modify_mol(molecule),
}

_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4)  # runs tools with a time limit


def _run_chemcrow(tool, **kwargs) -> dict:
    """Run one ChemCrow tool with its time limit; return its answer as {"result": text}."""
    limit = SLOW_TOOL_TIMEOUT_S.get(tool, TOOL_TIMEOUT_S)
    future = _POOL.submit(_RUNNERS[tool], **kwargs)
    try:
        text = future.result(timeout=limit)
    except concurrent.futures.TimeoutError:
        raise ToolError(f"{tool} took longer than {limit}s (network?). Try another tool.")
    return {"result": str(text).strip()[:3000]}  # cap very long answers


# Every tool the agent can run: ChemCrow's (wrapped) + our OPV tools.
# functools.partial "pre-fills" the tool name. (A lambda with a default argument
# called `name` broke Name2SMILES, whose own argument is also called `name`.)
TOOLS = {tool: functools.partial(_run_chemcrow, tool) for tool in _RUNNERS}
TOOLS.update(opv_tools.TOOLS)
TOOLS.update({tool: functools.partial(_mock, tool) for tool in MOCK_TOOLS})

# ---------------------------------------------------------------------------
# Descriptions the model sees. ChemCrow's own one-line descriptions, rewritten to
# say "name or SMILES" where our name resolution applies.
# ---------------------------------------------------------------------------

_MOL = {"type": "string", "description": "molecule name (e.g. 'aspirin', 'Y6') or SMILES"}


def _schema(name, description, params):
    """One tool description in OpenAI's function format; every listed argument is required."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": params, "required": list(params)}}}


SCHEMAS = {s["function"]["name"]: s for s in [
    _schema("Name2SMILES", "Input a molecule name, returns its SMILES (from PubChem).",
            {"name": {"type": "string", "description": "molecule name"}}),
    _schema("Mol2CAS", "Input a molecule (name or SMILES), returns its CAS registry number.", {"molecule": _MOL}),
    _schema("SMILES2Name", "Input a molecule, returns its common name (from PubChem).", {"molecule": _MOL}),
    _schema("PatentCheck", "Returns whether a molecule is patented.", {"molecule": _MOL}),
    _schema("MolSimilarity", "Returns the Tanimoto similarity (0 to 1) of two molecules.",
            {"molecule_a": _MOL, "molecule_b": _MOL}),
    _schema("SMILES2Weight", "Returns the molecular weight of a molecule.", {"molecule": _MOL}),
    _schema("FunctionalGroups", "Returns the list of functional groups in a molecule.", {"molecule": _MOL}),
    _schema("ExplosiveCheck", "Returns whether a molecule is classified as explosive (PubChem GHS data).", {"molecule": _MOL}),
    _schema("ControlChemCheck", "Returns whether a molecule is a controlled chemical (or highly similar to one).", {"molecule": _MOL}),
    _schema("SimilarityToControlChem", "Returns the highest similarity of a molecule to known controlled chemicals.", {"molecule": _MOL}),
    _schema("SafetySummary", "Returns a summary of safety information (operator safety, GHS, environmental risks). Only for molecules in PubChem.", {"molecule": _MOL}),
    _schema("Wikipedia", "Searches Wikipedia and returns a short summary. For general background questions.",
            {"query": {"type": "string", "description": "what to search for"}}),
    _schema("ModifyMol", "Input a molecule, returns modified versions of it (close analogs that can be made "
            "with known reactions).", {"molecule": _MOL}),
    # --- MOCK tools (eval only). Descriptions are ChemCrow's / LangChain's own. ---
    _schema("python_repl", "A Python shell. Use this to execute python commands. Input should be a valid "
            "python command. If you want to see the output of a value, you should print it out with `print(...)`.",
            {"code": {"type": "string", "description": "python code"}}),
    _schema("CustomTool", "TODO: describe what this tool does, its expected input (e.g. 'a SMILES string'), "
            "and what it returns.", {"query": {"type": "string", "description": "input"}}),
    _schema("LiteratureSearch", "Useful to answer questions that require technical knowledge. Ask a specific question.",
            {"query": {"type": "string", "description": "a specific question"}}),
    _schema("GetMoleculePrice", "Get the cheapest available price of a molecule.", {"molecule": _MOL}),
    _schema("WebSearch", "Input a specific question, returns an answer from web search. Do not mention any "
            "specific molecule names, but use more general features to formulate your questions.",
            {"query": {"type": "string", "description": "a specific question"}}),
    _schema("ReactionPredict", "Predict the outcome of a chemical reaction. Takes as input the reactants, "
            "returns the products.",
            {"reactants": {"type": "array", "items": _MOL, "description": "the reactant molecules"}}),
    _schema("ReactionRetrosynthesis", "Obtain the synthetic route to a chemical compound. Takes as input the "
            "product, returns recipe.", {"molecule": _MOL}),
    _schema("Human", "Ask the user a question. Use this when the request is unclear or information is missing.",
            {"question": {"type": "string", "description": "the question for the user"}}),
]}
SCHEMAS.update({s["function"]["name"]: s for s in opv_tools.TOOL_SCHEMAS})
# Order: real tools first, then mocks (so "all" lists are stable and readable).
REAL_TOOL_NAMES = [n for n in SCHEMAS if n not in MOCK_TOOLS]


# Placeholder tools: offered only on request. The 2026-11-20 baseline eval showed the
# model tries Om's "TODO" CustomTool as a last resort when other tools fail (fix 1).
PLACEHOLDER_TOOLS = ["CustomTool"]


def schemas(include_mock: bool, placeholders: bool = False) -> dict:
    """The tool descriptions to offer: real ones only (demos) or with mocks (the eval).

    placeholders=True also offers CustomTool (only to reproduce the baseline eval).
    """
    return {n: s for n, s in SCHEMAS.items()
            if (include_mock or n not in MOCK_TOOLS) and (placeholders or n not in PLACEHOLDER_TOOLS)}


def opv_names_in(text: str) -> list:
    """Molecule names from Kyle's OPV list that appear in `text` (e.g. 'Y6', 'PTB7-Th').

    Used by the router (fix 4): the baseline router sent "formula of Y6" to the
    lookup group, because it can't know Y6 is an OPV molecule. A word counts only if
    it has a letter AND (a digit or 2+ capital letters), so ordinary words and plain
    numbers never match (Kyle's list has molecules named "13", "14"), and words that
    look like SMILES (with = ( ) [ ] # @ / \\) are skipped.
    """
    found = []
    for word in text.split():
        word = re.sub(r"'s$", "", word.strip(".,;:!?\"'"))  # "Y6's" -> "Y6"
        if not word or any(c in word for c in "=()[]#@/\\"):
            continue
        has_letter = any(c.isalpha() for c in word)
        looks_like_name = has_letter and (any(c.isdigit() for c in word)
                                          or sum(c.isupper() for c in word) >= 2)
        entry = opv_tools.MOLECULES.get(opv_tools._norm(word)) if looks_like_name else None
        if entry is not None:
            found.append(entry["name"])
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------------------
# Toolsets: small groups of tools for one kind of task
# ---------------------------------------------------------------------------

TOOLSETS = {
    "lookup":   {"description": "identify a molecule: its SMILES, name, CAS number, or background information",
                 "tools": ["Name2SMILES", "SMILES2Name", "Mol2CAS", "Wikipedia"]},
    "analysis": {"description": "structure and properties: molecular weight, functional groups, similarity of two molecules",
                 "tools": ["SMILES2Weight", "FunctionalGroups", "MolSimilarity"]},
    "design":   {"description": "modify a molecule: make close, synthesizable variants of it",
                 "tools": ["ModifyMol"]},
    "reactions": {"description": "chemical reactions: predict reaction products, or plan how to synthesize a molecule",
                  "tools": ["ReactionPredict", "ReactionRetrosynthesis"]},
    "safety":   {"description": "safety: controlled chemicals, explosives, hazards and safety summaries",
                 "tools": ["ControlChemCheck", "SimilarityToControlChem", "ExplosiveCheck", "SafetySummary"]},
    "patents_prices": {"description": "patents and purchasing: is a molecule patented, what does it cost",
                       "tools": ["PatentCheck", "GetMoleculePrice"]},
    "research": {"description": "find information in scientific papers, on the web, or on Wikipedia",
                 "tools": ["LiteratureSearch", "WebSearch", "Wikipedia"]},
    "code":     {"description": "run Python code for calculations or data processing",
                 "tools": ["python_repl"]},
    "opv":      {"description": "the team's OPV donor/acceptor database: look up OPV molecules, find similar donors or acceptors, compare them",
                 "tools": ["find_molecule", "most_similar", "properties", "compare"]},
}
ALWAYS = ["Human"]  # offered with every toolset: the model can always ask the user
