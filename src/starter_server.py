"""
ADMET MCP Server (starter).

This is the server you will extend during the lab. Out of the box it ships
with one fully implemented tool (compute_toxicity_alerts), one resource
(reference://{name}), and one stub you will fill in (compute_absorption_profile).

Run locally with stdio transport (Phase 1 to 4):
    uv run src/starter_server.py

Or with Streamable HTTP transport (Phase 5):
    MCP_TRANSPORT=http uv run src/starter_server.py

Inspect with:
    npx @modelcontextprotocol/inspector uv run src/starter_server.py
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

# ---------------------------------------------------------------------------
# Logging: structured, single line, easy to grep during the hardening phase.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s",
)
log = logging.getLogger("admet")

# ---------------------------------------------------------------------------
# Database access. The SQLite file is built once via data/seed_db.py.
# ---------------------------------------------------------------------------
DB_PATH = Path(__file__).parent.parent / "data" / "admet_library.db"


def get_conn() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"{DB_PATH} not found. Run 'python data/seed_db.py' first."
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Filter catalogs (load once at module import; PAINS and Brenk ship with RDKit).
# ---------------------------------------------------------------------------
_pains_params = FilterCatalogParams()
_pains_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CATALOG = FilterCatalog(_pains_params)

_brenk_params = FilterCatalogParams()
_brenk_params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog(_brenk_params)


# ---------------------------------------------------------------------------
# Response models. Every value carries a confidence level so the LLM can
# reason about how much to trust each piece of evidence.
# ---------------------------------------------------------------------------
ConfidenceLevel = Literal[
    "experimental", "rule_based", "heuristic", "toy_model"
]


class Measurement(BaseModel):
    """A single measured or computed value with its confidence level."""

    value: float | int | bool | str
    confidence: ConfidenceLevel
    source: str = Field(
        description="Brief citation or method, e.g. 'RDKit Descriptors.MolWt'"
    )


class ToxicityAlert(BaseModel):
    """One liability flag raised by a substructure filter or heuristic."""

    name: str
    category: Literal["PAINS", "Brenk", "hERG_heuristic"]
    description: str
    confidence: ConfidenceLevel


class CompoundIdentity(BaseModel):
    smiles: str
    canonical_smiles: str
    canonical_name: str | None = None
    molecular_formula: str | None = None

class RuleResult(BaseModel):
    rule: str
    pass_: bool
    violations: list[str]
    confidence: ConfidenceLevel

class ToxicityProfile(BaseModel):
    compound: CompoundIdentity
    alerts: list[ToxicityAlert]
    overall_verdict: str
    interpretation: str
    sources: list[str]

class AbsorptionProfile(BaseModel):
    compound: CompoundIdentity
    descriptors: dict[str, Measurement]
    rules: list[RuleResult]
    overall_verdict: Literal["favorable", "borderline", "poor"]
    overall_confidence: ConfidenceLevel
    interpretation: str
    sources: list[str]


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------
def parse_smiles_or_raise(smiles: str) -> Chem.Mol:
    """Parse a SMILES string; raise a clear error if it cannot be parsed."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(
            f"Could not parse SMILES '{smiles}'. "
            "Verify chirality markers and ring closures."
        )
    return mol


def lookup_name(smiles: str) -> str | None:
    """Find the canonical name for a SMILES if it matches a library entry."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    canonical = Chem.MolToSmiles(mol)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT name FROM drugs WHERE smiles = ?", (canonical,)
        ).fetchone()
    return row["name"] if row else None


def build_identity(smiles: str) -> CompoundIdentity:
    mol = parse_smiles_or_raise(smiles)
    canonical = Chem.MolToSmiles(mol)
    return CompoundIdentity(
        smiles=smiles,
        canonical_smiles=canonical,
        canonical_name=lookup_name(smiles),
        molecular_formula=Chem.rdMolDescriptors.CalcMolFormula(mol),
    )


# ---------------------------------------------------------------------------
# Server instance.
# ---------------------------------------------------------------------------
mcp = FastMCP("admet-oracle")


# ===========================================================================
# TOOL 1 (PRE-BUILT): compute_toxicity_alerts
# ---------------------------------------------------------------------------
# Use this as a reference pattern when you implement compute_absorption_profile.
# Notice three things:
#   1. The docstring is what the LLM sees. Make it precise and actionable.
#   2. Every output field carries a confidence level.
#   3. Errors are raised with a structured message, not a generic exception.
# ===========================================================================
@mcp.tool()
def compute_toxicity_alerts(smiles: str) -> ToxicityProfile:
    """Scan a compound for toxicity liabilities.

    Runs three filters: PAINS (assay interference patterns from Baell &
    Holloway 2010), Brenk (unwanted reactive groups from Brenk et al.
    2008), and a hERG cardiac liability heuristic (basic amine plus
    high lipophilicity). All alerts are substructure or rule based and
    should be treated as flags for further investigation, not
    disqualifying evidence.

    Args:
        smiles: SMILES string of the compound to evaluate.

    Returns:
        A ToxicityProfile with the list of alerts and an overall verdict.
    """
    log.info(f"tool=compute_toxicity_alerts smiles={smiles!r}")

    identity = build_identity(smiles)
    mol = parse_smiles_or_raise(smiles)
    alerts: list[ToxicityAlert] = []

    # PAINS
    for entry in PAINS_CATALOG.GetMatches(mol):
        alerts.append(
            ToxicityAlert(
                name=entry.GetDescription(),
                category="PAINS",
                description="Pan-assay interference pattern; may give "
                "false positives in screening assays.",
                confidence="rule_based",
            )
        )

    # Brenk
    for entry in BRENK_CATALOG.GetMatches(mol):
        alerts.append(
            ToxicityAlert(
                name=entry.GetDescription(),
                category="Brenk",
                description="Reactive, unstable, or otherwise undesirable "
                "moiety per Brenk et al. 2008.",
                confidence="rule_based",
            )
        )

    # hERG heuristic: basic aliphatic N + logP > 3.7 is a coarse risk indicator.
    logp = Descriptors.MolLogP(mol)
    basic_amine_pattern = Chem.MolFromSmarts(
        "[NX3;!$(NC=O);!$(N=*);!$(N#*);!$([n])]"
    )
    has_basic_n = mol.HasSubstructMatch(basic_amine_pattern)
    if has_basic_n and logp > 3.7:
        alerts.append(
            ToxicityAlert(
                name="basic_amine_high_logp",
                category="hERG_heuristic",
                description=f"Basic amine plus logP={logp:.2f}. Coarse "
                "indicator of potential hERG channel binding.",
                confidence="heuristic",
            )
        )

    if not alerts:
        verdict = "clean"
        interp = "No PAINS, Brenk, or hERG heuristic alerts triggered."
    elif len(alerts) <= 2 and all(a.confidence == "heuristic" for a in alerts):
        verdict = "watch"
        interp = "Heuristic flags only; consider follow-up assays."
    else:
        verdict = "concern"
        interp = (
            f"{len(alerts)} alerts including substructure-based liabilities. "
            "Review each before progressing the compound."
        )

    return ToxicityProfile(
        compound=identity,
        alerts=alerts,
        overall_verdict=verdict,
        interpretation=interp,
        sources=[
            "Baell & Holloway 2010 (PAINS)",
            "Brenk et al. 2008 (unwanted moieties)",
            "hERG heuristic: basic amine + logP > 3.7",
        ],
    )


# ===========================================================================
# TOOL 2 (STUB): compute_absorption_profile
# ---------------------------------------------------------------------------
# Implement this in Phase 2. Specification:
#
#   Input:  smiles (str)
#
#   Behaviour:
#       1. Parse the SMILES (use parse_smiles_or_raise).
#       2. Compute these descriptors via RDKit:
#            - molecular weight (Descriptors.MolWt)
#            - logP (Descriptors.MolLogP)
#            - topological polar surface area (Descriptors.TPSA)
#            - hydrogen bond donors (Descriptors.NumHDonors)
#            - hydrogen bond acceptors (Descriptors.NumHAcceptors)
#            - rotatable bonds (Descriptors.NumRotatableBonds)
#       3. Apply three rule sets:
#            Lipinski Rule of Five
#                MW <= 500, logP <= 5, HBD <= 5, HBA <= 10
#            Veber
#                rotatable bonds <= 10, TPSA <= 140
#            Egan
#                logP <= 5.88, TPSA <= 131.6
#       4. For each rule, return pass/fail and the violations list.
#       5. Compute an overall verdict:
#            "favorable"  if all three rules pass
#            "borderline" if exactly one rule fails
#            "poor"       if two or more fail
#       6. Confidence: "experimental" for descriptors, "rule_based" for
#          rules, "heuristic" for the overall verdict.
#
#   Output:
#       Define a Pydantic model AbsorptionProfile that mirrors the shape of
#       ToxicityProfile (compound identity, per-rule results, verdict,
#       interpretation, sources).
#
#   Acceptance test: passing aspirin SMILES returns verdict="favorable".
# ===========================================================================

@mcp.tool()
def compute_absorption_profile(smiles: str) -> AbsorptionProfile:
    """
    Evaluate oral absorption potential via Lipinski, Veber, and Egan
    rules. Returns descriptor values, per-rule pass/fail, and an overall
    verdict. Confidence: descriptors are experimental (deterministic
    RDKit calculations); rule verdicts are rule_based; the overall
    verdict is heuristic.
    """
    log.info(f"tool=compute_absorption_profile smiles={smiles!r}")

    identity = build_identity(smiles)
    mol = parse_smiles_or_raise(smiles)

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    rotb = Descriptors.NumRotatableBonds(mol)

    descriptors = {
        "mw": Measurement(value=round(mw, 2), confidence="experimental",
                          source="RDKit Descriptors.MolWt"),
        "logp": Measurement(value=round(logp, 2), confidence="experimental",
                            source="RDKit Crippen logP"),
        "tpsa": Measurement(value=round(tpsa, 2), confidence="experimental",
                            source="RDKit Descriptors.TPSA"),
        "hbd": Measurement(value=hbd, confidence="experimental",
                           source="RDKit Descriptors.NumHDonors"),
        "hba": Measurement(value=hba, confidence="experimental",
                           source="RDKit Descriptors.NumHAcceptors"),
        "rotatable_bonds": Measurement(value=rotb, confidence="experimental",
                                       source="RDKit Descriptors.NumRotatableBonds"),
    }

    # Lipinski Rule of Five
    lipinski_violations = []
    if mw > 500: lipinski_violations.append(f"MW={mw:.1f} > 500")
    if logp > 5: lipinski_violations.append(f"logP={logp:.2f} > 5")
    if hbd > 5: lipinski_violations.append(f"HBD={hbd} > 5")
    if hba > 10: lipinski_violations.append(f"HBA={hba} > 10")

    # Veber
    veber_violations = []
    if rotb > 10: veber_violations.append(f"rotatable_bonds={rotb} > 10")
    if tpsa > 140: veber_violations.append(f"TPSA={tpsa:.1f} > 140")

    # Egan
    egan_violations = []
    if logp > 5.88: egan_violations.append(f"logP={logp:.2f} > 5.88")
    if tpsa > 131.6: egan_violations.append(f"TPSA={tpsa:.1f} > 131.6")

    rules = [
        RuleResult(rule="lipinski", pass_=not lipinski_violations,
                   violations=lipinski_violations, confidence="rule_based"),
        RuleResult(rule="veber", pass_=not veber_violations,
                   violations=veber_violations, confidence="rule_based"),
        RuleResult(rule="egan", pass_=not egan_violations,
                   violations=egan_violations, confidence="rule_based"),
    ]

    failures = sum(1 for r in rules if not r.pass_)
    if failures == 0:
        verdict, interp = "favorable", "All three rule sets pass."
    elif failures == 1:
        failed = next(r.rule for r in rules if not r.pass_)
        verdict, interp = "borderline", f"Single rule failed ({failed})."
    else:
        verdict, interp = "poor", f"{failures} of 3 rule sets failed."

    return AbsorptionProfile(
        compound=identity,
        descriptors=descriptors,
        rules=rules,
        overall_verdict=verdict,
        overall_confidence="heuristic",
        interpretation=interp,
        sources=[
            "Lipinski et al. 1997 (Rule of Five)",
            "Veber et al. 2002 (oral bioavailability)",
            "Egan et al. 2000 (passive absorption)",
        ],
    )


# ===========================================================================
# RESOURCE 1 (PRE-BUILT): reference://{name}
# ===========================================================================
@mcp.resource("reference://{name}")
def reference_compound(name: str) -> str:
    """Return canonical SMILES and identifying info for a named drug.

    Use names like 'aspirin', 'imatinib', 'fluoxetine'. Lookup is
    case-insensitive. This resource lets the LLM ground its analysis on
    real compounds without inventing SMILES strings.
    """
    log.info(f"resource=reference name={name!r}")
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM drugs WHERE name_lower = ?", (name.lower(),)
        ).fetchone()
    if row is None:
        return json.dumps(
            {"error": f"No reference compound named '{name}' in library."}
        )
    return json.dumps(
        {
            "drug_id": row["drug_id"],
            "name": row["name"],
            "smiles": row["smiles"],
            "inchi_key": row["inchi_key"],
            "therapeutic_class": row["therapeutic_class"],
            "route_of_admin": row["route_of_admin"],
            "approval_year": row["approval_year"],
            "known_admet_flags": json.loads(row["known_admet_flags"]),
        },
        indent=2,
    )


# ===========================================================================
# RESOURCE 2 (STUB): compound://{drug_id}
# ---------------------------------------------------------------------------
# Implement this in Phase 3. Specification:
#   - URI template: compound://{drug_id}
#   - Look up by drug_id (e.g. "DB00945")
#   - Return the same JSON shape as reference_compound
#   - On miss, return a JSON object with an "error" field, do not raise
# ===========================================================================
@mcp.resource("compound://{drug_id}")
def compound_record(drug_id: str) -> str:
    """Look up a compound by DrugBank-style ID."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM drugs WHERE drug_id = ?", (drug_id,)
        ).fetchone()
    if row is None:
        return json.dumps({"error": f"No compound with id '{drug_id}'."})
    return json.dumps({k: row[k] for k in row.keys()}, indent=2)


# ===========================================================================
# PROMPT (STUB): admet_triage
# ---------------------------------------------------------------------------
# Implement this in Phase 4. Specification:
#   - Name: admet_triage
#   - Args: compound_identifier (str), therapeutic_context (str), concerns (str)
#   - Return a string instruction that asks the model to:
#       1. Resolve the compound via reference:// or compound://
#       2. Call both ADMET tools
#       3. Synthesize a verdict that respects confidence levels
# ===========================================================================
@mcp.prompt()
def admet_triage(
    compound_identifier: str,
    therapeutic_context: str,
    concerns: str,
) -> str:
    """
    Generate an ADMET triage instruction for a specific compound.

    Use when a medicinal chemist asks for a structured first-pass
    assessment of a drug candidate. Produces a multi-step instruction
    that asks the model to ground the analysis in real data (via the 
    reference:// or compound:// resources), run both ADMET tools, and
    synthesize a verdict that explicitly respects confidence levels.
    """
    return f"""\
    You are an experience medicinal chemist performing an ADMET triage.

    Compound under review: {compound_identifier}
    Therapeutic context: {therapeutic_context}
    Specific concerns raised by the team: {concerns}

    Follow this protocol exactly:

    1. RESOLVE THE COMPOUND.
    Read the resource reference://{{name}} if you were given a drug name,
    or compound://{{drug_id}} if you were given an ID. Confirm the
    canonical SMILES before proceeding. If the rsources returns an
    error field, stop and report that the compound counld not be identified
    rather than guessing a SMILES.

    2. RUN BOTH ADMET TOOLS.
    Call compute_absorption_profile and compute_toxicity_alerts.

    3. SYNTHESIZE A VERDICT.
    Synthesize a verdict that explicitly distinguishes between
    experimental measurements, rule_based determinations, and
    heuristic flags. Treat heuristic flags as 'investigate further'
    rather than disqualifying.

    Do not collapse these into a single number. The reader needs to know which
    conclusions are robust and which are guesses.

    4. RECOMMEND.
    Close with a one-paragraph recommendation in langague a medicinal chemist
    would use, addressing the specific concerns above ({concerns}). If the data
    is inconclusive, say so plainly and suggest what experimental follow-up would
    resolve the ambiguity.

    Do not editorialize beyond the data. Do not invent values that the tools 
    did not return.
    """


# ---------------------------------------------------------------------------
# Entry point. Transport selection happens via env var so we do not have
# to edit the file when switching from stdio to streamable HTTP in Phase 5.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "http":
        log.info("Starting on streamable-http transport at port 8000")
        mcp.run(transport="streamable-http")
    else:
        log.info("Starting on stdio transport")
        mcp.run(transport="stdio")
