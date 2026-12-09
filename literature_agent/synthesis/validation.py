"""Structural and source-bound validation. Quote presence is not human review."""

from __future__ import annotations

import copy
import math
import re
from typing import Any

from scripts.source_first_device_extraction import quote_span

from .schema import build_schema


def source_numbers(text: str) -> list[float]:
    """Read unit-attached and thousands-separated numbers without formula digits."""
    pattern = r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\d.])"
    return [float(number.replace(",", "")) for number in re.findall(pattern, text.replace("−", "-"))]


def explicit_synthesis_failure(quote: str) -> bool:
    formation = r"(?:form\w*|obtain\w*|yield\w*|crystalli[sz]\w*|synthesi[sz]\w*|produc\w*)"
    negative = r"(?:could not|cannot|can not|did not|does not|do not|would not)\s+(?:be\s+)?" + formation
    failed = r"(?:failed|unable)\s+to\s+" + formation
    unsuccessful = r"unsuccessful\s+(?:synthesis|crystalli[sz]ation|formation|attempt)"
    absent = r"no\s+(?:(?:perovskite|crystal|target.phase)\s+(?:formation|crystalli[sz]ation)|(?:formation|crystalli[sz]ation)\s+of\s+(?:the\s+)?(?:target|perovskite|crystal|phase))"
    lead = r"did not\s+(?:lead|result)\s+(?:to|in)\s+(?:the\s+)?(?:formation|crystalli[sz]ation)"
    return bool(re.search("|".join((negative, failed, unsuccessful, absent, lead)), quote, re.I))


def unit_in_quote(unit: str, quote: str) -> bool:
    aliases = {
        "°C": ["°C", "° C", "degrees C", "degrees Celsius", "Celsius"],
        "C": ["°C", "° C", "degrees C", "degrees Celsius", "Celsius"],
        "degC": ["°C", "° C", "degrees C", "degrees Celsius", "Celsius"],
        "K": ["K", "Kelvin"], "s": ["s", "sec", "second", "seconds"],
        "min": ["min", "minute", "minutes"], "h": ["h", "hr", "hour", "hours"],
        "day": ["d", "day", "days"], "M": ["M", "mol/L", "mol L-1"],
        "mM": ["mM", "mmol/L", "mmol L-1"], "%": ["%", "percent"],
        "µL": ["µL", "μL", "uL", "µl", "μl", "ul"], "μL": ["µL", "μL", "uL", "µl", "μl", "ul"],
        "uL": ["µL", "μL", "uL", "µl", "μl", "ul"], "mL": ["mL", "ml"],
        "Å": ["Å", "angstrom", "Angstrom"], "rpm": ["rpm", "r.p.m."],
        "mg/mL": ["mg/mL", "mg/ml", "mg mL-1", "mg mL -1", "mg ml-1", "mg ml -1"],
        "uL/mL": ["uL/mL", "uL mL-1", "uL mL -1", "µL mL-1", "μL mL-1"],
    }
    text = quote.replace("−", "-").replace("⁻¹", "-1")
    return any(re.search(r"(?<![A-Za-z])" + re.escape(alias).replace(r"\ ", r"\s*") + r"(?![A-Za-z])", text)
               for alias in aliases.get(unit, [unit]))


def iter_facts(value: Any, path: str = ""):
    if isinstance(value, dict):
        if {"value", "status", "evidence_ids"} <= value.keys():
            yield path, value
        else:
            for key, item in value.items():
                yield from iter_facts(item, path + "/" + key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from iter_facts(item, path + "/" + str(index))


def schema_errors(payload: dict) -> list[dict]:
    from jsonschema import Draft202012Validator
    issues = [{"path": "/" + "/".join(map(str, error.absolute_path)), "code": "schema", "message": error.message}
              for error in Draft202012Validator(build_schema()).iter_errors(payload)]
    def finite(value, path=""):
        if isinstance(value, float) and not math.isfinite(value):
            issues.append({"path": path, "code": "nonfinite_value", "message": "JSON numbers must be finite."})
        elif isinstance(value, dict):
            for key, item in value.items():
                finite(item, path + "/" + key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                finite(item, path + "/" + str(index))
    finite(payload)
    return issues


def validate_sample(sample: dict, bundle: dict, *, allowed_chunk: dict | None = None) -> tuple[dict, list[dict]]:
    """Return enriched copy plus errors; reject entire samples with unsafe claims."""
    result = copy.deepcopy(sample)
    issues = []

    def error(path, code, message):
        issues.append({"path": path, "code": code, "message": message})

    evidence = {}
    for index, item in enumerate(result.get("evidence", [])):
        path = f"/evidence/{index}"
        identity = item["evidence_id"]
        if identity in evidence:
            error(path, "duplicate_evidence_id", identity)
            continue
        spans = []
        for segment in bundle["segments"]:
            if item["document_id"] != segment["document_id"]:
                continue
            if allowed_chunk is not None:
                if segment["document_id"] != allowed_chunk["document_id"]:
                    continue
                segment = allowed_chunk
            span = quote_span(item["quote"], segment)
            if span:
                spans.append(span)
        spans = sorted(set(spans))
        if not spans:
            error(path, "quote_not_found", "Quote must occur in the analyzed source, outside references.")
            continue
        requested = (item.get("start"), item.get("end"))
        if requested[0] is not None and requested not in spans:
            error(path, "incorrect_offsets", "Supplied offsets do not identify the quoted evidence.")
            continue
        start, end = requested if requested in spans else spans[0]
        item.update({"start": start, "end": end})
        document = next(doc for doc in bundle["documents"] if doc["id"] == item["document_id"])
        page_markers = list(re.finditer(r"\[PAGE (\d+)\]", document["text"][:start]))
        if page_markers:
            true_page = int(page_markers[-1].group(1))
            if item.get("page") not in (None, true_page):
                error(path, "incorrect_page", "Page does not match the extracted PDF page marker.")
            item["page"] = true_page
        elif item.get("page") is not None:
            error(path, "unverifiable_page", "Text sources have no verified PDF pagination; use locator.")
        evidence[identity] = item

    def check_refs(refs, path, required=True):
        if required and not refs:
            error(path, "missing_evidence", "A nonmissing claim needs source evidence.")
        for ref in refs:
            if ref not in evidence:
                error(path, "dangling_evidence", ref)

    for path, fact in iter_facts(result):
        missing = fact["status"] == "missing"
        value = fact["value"]
        if missing:
            if value is not None and not (path == "/route" and value == "unknown"):
                error(path, "missing_with_value", "Missing claims cannot carry a scientific value.")
            if fact["evidence_ids"]:
                check_refs(fact["evidence_ids"], path, required=False)
            continue
        if value is None:
            error(path, "null_nonmissing", "Use missing status for an absent value.")
        check_refs(fact["evidence_ids"], path)
        if fact["status"] == "derived" and not fact.get("derivation"):
            error(path, "missing_derivation", "Derived values need an explicit derivation.")
        numeric_values = value if isinstance(value, list) else [value]
        quote = " ".join(evidence[ref]["quote"] for ref in fact["evidence_ids"] if ref in evidence)
        numbers = source_numbers(quote)
        numeric_string = isinstance(value, str) and re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value.strip())
        if numeric_string:
            error(path, "numeric_string", "Encode numerical values as JSON numbers so unit and support checks apply.")
        if fact["status"] == "reported" and any(isinstance(n, (int, float)) and not isinstance(n, bool) for n in numeric_values):
            if fact["unit"] and not unit_in_quote(fact["unit"], quote):
                error(path, "unit_not_in_evidence", "The reported unit must occur in the evidence; conversions must be derived.")
        key = path.rsplit("/", 1)[-1]
        if fact["unit"] and fact["status"] != "ambiguous":
            temperature_units = {"°C", "C", "degC", "K", "°F", "F"}
            time_units = {"s", "sec", "second", "seconds", "min", "minute", "minutes", "h", "hr", "hour", "hours", "d", "day", "days"}
            expected = temperature_units if key in {"temperature", "annealing_temperature", "post_deposition_temperature"} else time_units if key in {"duration", "time", "aging_time"} else {"rpm"} if key in {"spin_speed", "spin_coating_speed", "rotation_speed"} else None
            if expected is not None and fact["unit"] not in expected:
                error(path, "unit_dimension", "The unit is incompatible with the named physical parameter.")
        for number in numeric_values:
            if isinstance(number, (int, float)) and not isinstance(number, bool):
                if not math.isfinite(number):
                    error(path, "nonfinite_value", "Scientific numbers must be finite.")
                elif fact["status"] == "reported" and not any(math.isclose(number, original, rel_tol=1e-8, abs_tol=1e-8) for original in numbers):
                    error(path, "number_not_in_evidence", f"Reported value {number} is absent from its evidence; mark a conversion derived.")

    outcome = result["outcome"]
    outcome_refs = outcome["evidence_ids"]
    check_refs(outcome_refs, "/outcome", required=outcome["classification"] != "missing_experimental_evidence")
    if outcome["classification"] == "documented_unsuccessful_synthesis":
        quote = " ".join(evidence[ref]["quote"] for ref in outcome_refs if ref in evidence)
        if not explicit_synthesis_failure(quote):
            error("/outcome", "negative_result_not_explicit", "Failure classification requires an explicitly reported unsuccessful attempt.")
    for group, key in (("operations", "operation_id"), ("observed_phases", "phase_id"), ("optical_measurements", "measurement_id")):
        identities = [item[key] for item in result.get(group, [])]
        if len(identities) != len(set(identities)):
            error("/" + group, "duplicate_id", key)
    sequences = [operation["sequence"] for operation in result["operations"]]
    if sequences != sorted(set(sequences)):
        error("/operations", "operation_order", "Operations must have unique increasing sequence numbers.")
    phases = {phase["phase_id"] for phase in result.get("observed_phases", [])}
    operations = {operation["operation_id"] for operation in result["operations"]}
    check_refs(result.get("sample_identity_evidence_ids", []), "/sample_identity_evidence_ids", required=False)
    structures = [("/structure", result["structure"])] if "structure" in result else []
    structures.extend((f"/phase_structures/{index}", structure) for index, structure in enumerate(result.get("phase_structures", [])))
    for path, structure in structures:
        for ref in structure.get("phase_ids", []):
            if ref not in phases:
                error(path, "dangling_phase", ref)
        if len(phases) > 1 and not structure.get("phase_ids") and any(fact["status"] != "missing" for _, fact in iter_facts(structure)):
            error(path, "ambiguous_structure_phase", "Assign structural measurements/CIFs to a phase in a mixed-phase sample.")
    for index, measurement in enumerate(result.get("optical_measurements", [])):
        value = measurement["value"]
        optical_quote = " ".join(evidence[ref]["quote"] for ref in value["evidence_ids"] if ref in evidence)
        if re.search(r"\b(?:DFT|density.functional|calculated (?:optical |electronic )?(?:band\s*gap|gap)|computed (?:band\s*gap|gap))\b", optical_quote, re.I):
            error(f"/optical_measurements/{index}", "computed_optical_evidence", "Narrow the evidence to an experimental measurement; calculated gaps belong in computational_links.")
        if isinstance(value["value"], (int, float)):
            if measurement["kind"] == "plqy" and value["unit"] in {"%", "percent", "fraction"}:
                maximum = 1 if value["unit"] == "fraction" else 100
                if not 0 <= value["value"] <= maximum:
                    error(f"/optical_measurements/{index}", "plqy_range", "PLQY is outside its stated unit range.")
            elif measurement["kind"] in {"bandgap", "pl_peak", "absorption_peak", "fwhm", "exciton_binding_energy"} and value["value"] <= 0:
                error(f"/optical_measurements/{index}", "optical_range", "Measured optical energy/wavelength/width must be positive.")
        for ref in measurement.get("phase_ids", []):
            if ref not in phases:
                error(f"/optical_measurements/{index}", "dangling_phase", ref)
        for ref in measurement.get("operation_ids", []):
            if ref not in operations:
                error(f"/optical_measurements/{index}", "dangling_operation", ref)
    if result["route"]["value"] == "computational_only" and result.get("optical_measurements"):
        error("/optical_measurements", "computational_optics", "Calculated properties belong in computational_links.")
    for index, link in enumerate(result.get("computational_links", [])):
        check_refs(link.get("evidence_ids", []), f"/computational_links/{index}")
        if link["match_status"] == "confirmed":
            error(f"/computational_links/{index}", "unverified_structure_match", "Machine extractions can propose candidate DFT matches; confirmation requires independent structural adjudication.")
        if link["match_status"] == "confirmed" and set(link["comparison_basis"]) != {"composition", "protonation", "layer_number", "crystal_structure"}:
            error(f"/computational_links/{index}", "incomplete_structure_match", "A confirmed DFT match requires all four comparison criteria.")
    result["review_status"] = "needs_review"
    return result, issues
