"""Versioned JSON Schema shared by the prompt, validator, and downstream users."""

from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK_PATH = ROOT / "config/domain_packs/hybrid_perovskite_synthesis.json"
SCHEMA_PATH = ROOT / "config/schemas/hybrid_perovskite_synthesis.schema.json"

ROUTES = ["solution_processed_thin_film", "film_from_redissolved_crystals", "sequential_deposition",
          "single_crystal", "powder_bulk", "nanocrystal", "mechanochemical", "vapor_deposition",
          "sol_gel", "hydrothermal", "precipitation", "computational_only", "other", "unknown"]
OUTCOMES = ["successful_synthesis", "documented_unsuccessful_synthesis", "competing_phase_formation",
            "mixed_phases", "ambiguous", "missing_experimental_evidence"]


def obj(properties: dict, required: tuple | list = (), **kwargs) -> dict:
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False, **kwargs}


def array(items: dict, **kwargs) -> dict:
    return {"type": "array", "items": items, **kwargs}


TEXT = {"type": "string", "minLength": 1}
REFS = array(TEXT, uniqueItems=True)
FACT = {"$ref": "#/$defs/fact"}


def facts(*names: str) -> dict:
    return {name: copy.deepcopy(FACT) for name in names}


def build_schema() -> dict:
    fact = obj({
        "value": {"type": ["string", "number", "boolean", "array", "null"],
                  "items": {"type": ["string", "number"]}},
        "unit": {"type": ["string", "null"]},
        "status": {"enum": ["reported", "derived", "inferred", "ambiguous", "missing"]},
        "confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "evidence_ids": REFS, "derivation": TEXT,
    }, ("value", "unit", "status", "confidence", "evidence_ids"))
    route = copy.deepcopy(fact)
    route["properties"]["value"] = {"enum": ROUTES}
    evidence = obj({"evidence_id": TEXT, "document_id": TEXT, "quote": {"type": "string", "minLength": 8},
                    "locator": {"type": ["string", "null"]},
                    "page": {"type": ["integer", "null"], "minimum": 1},
                    "start": {"type": "integer", "minimum": 0},
                    "end": {"type": "integer", "minimum": 1}},
                   ("evidence_id", "document_id", "quote"))
    operation = obj({"operation_id": TEXT, "sequence": {"type": "integer", "minimum": 1},
                     "kind": {"enum": ["mixing", "aging", "deposition", "annealing", "post_processing",
                                        "crystallization", "precipitation", "washing", "drying", "other"]},
                     "parameters": {"type": "object", "additionalProperties": FACT}},
                    ("operation_id", "sequence", "kind", "parameters"))
    optical = obj({"measurement_id": TEXT,
                   "kind": {"enum": ["bandgap", "pl_peak", "plqy", "absorption_peak", "absorption",
                                      "fwhm", "exciton_binding_energy"]},
                   "value": FACT, "conditions": {"type": "object", "additionalProperties": FACT},
                   "phase_ids": REFS, "operation_ids": REFS},
                  ("measurement_id", "kind", "value"))
    sample = obj({
        "sample_id": TEXT, "sample_label": TEXT, "source_sample_id": TEXT, "source_response_id": TEXT,
        "sample_identity_evidence_ids": REFS, "route": route,
        "material": obj(facts("composition", "observed_composition", "dimensionality", "nominal_layer_number",
                              "observed_layer_number", "family")),
        "spacers": array(obj(facts("registry_id", "name", "smiles", "inchi", "inchikey", "protonation_state",
                                   "formal_charge", "mixing_ratio", "salt", "isomer"))),
        "precursors": array(obj(facts("name", "formula", "amount", "mass", "volume", "concentration",
                                      "stoichiometry", "purity"))),
        "solvents": array(obj(facts("name", "volume", "ratio", "role"))),
        "additives": array(obj(facts("name", "amount", "concentration", "role"))),
        "operations": array(operation), "target_phases": array(FACT),
        "observed_phases": array(obj({"phase_id": TEXT, **facts("identity", "composition", "layer_number",
                                      "phase_fraction", "characterization", "purity", "role")}, ("phase_id", "identity"))),
        "structure": obj({"phase_ids": REFS, **facts("cif_reference", "cif_url", "space_group", "lattice_a", "lattice_b", "lattice_c",
                               "alpha", "beta", "gamma", "interlayer_spacing", "octahedral_tilt",
                               "bond_lengths", "bond_angles", "distortions", "orientation", "measurement_conditions")}),
        "phase_structures": array(obj({"phase_ids": array(TEXT, minItems=1, uniqueItems=True),
            **facts("cif_reference", "cif_url", "space_group", "lattice_a", "lattice_b", "lattice_c",
                    "alpha", "beta", "gamma", "interlayer_spacing", "octahedral_tilt", "bond_lengths",
                    "bond_angles", "distortions", "orientation", "measurement_conditions")}, ("phase_ids",))),
        "optical_measurements": array(optical),
        "outcome": obj({"classification": {"enum": OUTCOMES}, "evidence_ids": REFS,
                        "explanation": FACT}, ("classification", "evidence_ids")),
        "computational_links": array(obj({"structure_id": TEXT, "source": TEXT,
            "evidence_ids": REFS,
            "match_status": {"enum": ["candidate", "confirmed", "rejected"]},
            "comparison_basis": array({"enum": ["composition", "protonation", "layer_number", "crystal_structure"]}),
            **facts("cif_reference", "poscar_reference", "method", "calculated_bandgap", "formation_energy")},
            ("structure_id", "source", "match_status", "comparison_basis", "evidence_ids"))),
        "evidence": array(evidence), "review_status": {"const": "needs_review"},
    }, ("sample_id", "sample_label", "route", "material", "operations", "outcome", "evidence"))
    publication = obj({"doi": TEXT, "title": TEXT, "year": {"type": ["integer", "null"]}}, ("doi",))
    document = obj({"id": TEXT, "kind": {"enum": ["main_text", "supplementary"]},
                    "path": {"type": ["string", "null"]}, "url": {"type": ["string", "null"]},
                    "sha256": {"type": ["string", "null"]},
                    "text_sha256": {"type": ["string", "null"]},
                    "retrieval_status": {"enum": ["retrieved", "not_retrieved", "failed", "unknown"]}},
                   ("id", "kind", "retrieval_status"))
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://literatureagent.local/schemas/hybrid-perovskite-synthesis/1.0.0",
            "title": "LiteratureAgent hybrid-perovskite synthesis samples",
            **obj({"schema_version": {"const": "1.0.0"}, "mode": {"const": "hybrid_perovskite_synthesis"},
                   "publication": publication, "documents": array(document), "samples": array({"$ref": "#/$defs/sample"}),
                   "annotation_status": {"enum": ["model_generated_unverified", "model_assisted_unverified"]}},
                  ("schema_version", "mode", "publication", "documents", "samples", "annotation_status")),
            "$defs": {"fact": fact, "sample": sample}}


def write_schema(path: Path = SCHEMA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_schema(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
