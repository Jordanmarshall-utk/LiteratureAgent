"""Deterministic, annotation-aware comparison of synthesis extraction systems.

The evaluator accepts the synthesis ``samples`` envelope or a list of samples.
Reference records require independent human annotation metadata. JSON pointers
specify the *only* fields annotated by a dataset; absent annotations are never
silently converted into negative answers. External adapters preserve raw labels.
This module deliberately has no model, pandas, database, or network dependency.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterable
import unicodedata


class BenchmarkError(ValueError):
    """Reference integrity, identity, coverage, or split configuration error."""


def normalize_doi(value: str | None) -> str:
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(value or "").strip(), flags=re.I).lower()


def _samples(value: dict | list) -> list[dict]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and isinstance(value.get("samples"), list):
        return [dict(record, publication=value["publication"])
                if "publication" not in record and "publication" in value else record
                for record in value["samples"]]
    raise BenchmarkError("Expected a list of samples or an object with a samples array")


def _publication(record: dict) -> str:
    publication = record.get("publication", {})
    return normalize_doi(publication.get("doi") or record.get("doi"))


def _key(record: dict) -> tuple[str, str]:
    sample_id = record.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise BenchmarkError("Every record requires a nonempty sample_id")
    return _publication(record), sample_id


def _index(records: Iterable[dict]) -> dict[tuple[str, str], dict]:
    result = {}
    for record in records:
        key = _key(record)
        if key in result:
            raise BenchmarkError(f"Duplicate publication/sample identity: {key}")
        result[key] = record
    return result


def align_prediction_samples(predictions: dict | list, crosswalk: list[dict]) -> dict | list:
    """Apply an explicit, adjudicated ID crosswalk without guessing associations.

    This aligns independently generated IDs from LiteratureAgent/Wolverton to
    annotation IDs. DOI and sample matching never use numerical reference values.
    Ambiguous many-to-one mappings fail rather than merge experimental records.
    """
    mapping = {}
    destinations = set()
    for item in crosswalk:
        publication = normalize_doi(item.get("doi"))
        source = item.get("predicted_sample_id")
        target = item.get("reference_sample_id")
        if not publication or not source or not target:
            raise BenchmarkError("Crosswalk requires doi, predicted_sample_id, reference_sample_id")
        key, destination = (publication, source), (publication, target)
        if key in mapping or destination in destinations:
            raise BenchmarkError("Crosswalk must be one-to-one within each publication")
        mapping[key] = target
        destinations.add(destination)
    records = deepcopy(_samples(predictions))
    _index(records)
    for record in records:
        key = _key(record)
        if key in mapping:
            record["sample_id"] = mapping[key]
    _index(records)
    return dict(deepcopy(predictions), samples=records) if isinstance(predictions, dict) else records


def validate_splits(records: dict | list) -> dict:
    """Reject publication overlap, including an explicit source_group_id alias.

    source_group_id must identify the same paper across DOI/arXiv aliases when
    those cannot be resolved by DOI alone. No random row-level split is made.
    """
    groups: dict[str, set[str]] = defaultdict(set)
    for record in _samples(records):
        annotation = record.get("annotation", {})
        split = annotation.get("split")
        if not split:
            raise BenchmarkError("Reference annotation requires an explicit split")
        identifiers = [x for x in (_publication(record), annotation.get("source_group_id")) if x]
        if not identifiers:
            raise BenchmarkError("Reference needs a DOI or source_group_id for publication isolation")
        for identifier in identifiers:
            groups[str(identifier)].add(str(split))
    leaks = {key: sorted(splits) for key, splits in groups.items() if len(splits) > 1}
    if leaks:
        raise BenchmarkError(f"Publication overlap between splits: {leaks}")
    return {"publication_groups": len(groups), "overlap": []}


def resolve_pointer(record: Any, pointer: str) -> Any:
    """Resolve a JSON pointer; a missing covered field is an explicit negative."""
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise BenchmarkError(f"Coverage must contain JSON pointers: {pointer!r}")
    current = record
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            if not part.isdigit() or int(part) >= len(current):
                return None
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current.get(part)
        else:
            return None
    return current


_METADATA = {"evidence", "evidence_ids", "confidence", "status", "annotation", "notes", "review_status"}
_IDS = {"operation_id", "measurement_id", "phase_id", "spacer_id", "precursor_id", "solvent_id", "additive_id", "sequence"}


def _is_fact(value: Any) -> bool:
    return (isinstance(value, dict) and "value" in value and not isinstance(value["value"], dict)
            and ("unit" in value or "status" in value or set(value) <= {"value"}))


def _semantic(value: Any) -> Any:
    if isinstance(value, dict):
        if _is_fact(value):
            if value["value"] is None:
                return None
            return {"value": _semantic(value["value"]), "unit": value.get("unit")}
        return {k: _semantic(v) for k, v in value.items() if k not in _METADATA | _IDS}
    if isinstance(value, list):
        return [_semantic(v) for v in value]
    return value


def _text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().split())


def _identity(value: str, aliases: dict[str, str], path: str = "") -> str:
    normalized = _text(value)
    # Formulas and SMILES remain case sensitive (Co is not CO). Names and route
    # labels can be matched case-insensitively; chemical aliases are opt-in.
    if normalized in aliases:
        return aliases[normalized]
    if any(part in {"smiles", "formula", "composition", "observed_composition", "inchi", "inchikey", "registry_id"}
           for part in path.split("/")):
        return normalized
    if re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", normalized) or any(c in normalized for c in "[]@=#"):
        return normalized
    folded = normalized.casefold()
    return aliases.get(folded, folded)


# dimension, multiplier, offset to a common unit. No cross-dimension conversion.
_UNITS = {
    "s": ("time", 1., 0.), "sec": ("time", 1., 0.), "seconds": ("time", 1., 0.),
    "min": ("time", 60., 0.), "minutes": ("time", 60., 0.),
    "h": ("time", 3600., 0.), "hr": ("time", 3600., 0.), "hours": ("time", 3600., 0.),
    "d": ("time", 86400., 0.), "days": ("time", 86400., 0.),
    "C": ("temperature", 1., 273.15), "°C": ("temperature", 1., 273.15),
    "degC": ("temperature", 1., 273.15), "K": ("temperature", 1., 0.),
    "°F": ("temperature", 5./9., 255.3722222222222),
    "nm": ("length", 1., 0.), "um": ("length", 1000., 0.), "µm": ("length", 1000., 0.),
    "μm": ("length", 1000., 0.), "Å": ("length", .1, 0.), "angstrom": ("length", .1, 0.),
    "m": ("length", 1e9, 0.), "mm": ("length", 1e6, 0.),
    "eV": ("energy", 1., 0.), "meV": ("energy", .001, 0.),
    "M": ("molarity", 1., 0.), "mol/L": ("molarity", 1., 0.), "mol L-1": ("molarity", 1., 0.),
    "mM": ("molarity", .001, 0.), "mmol/L": ("molarity", .001, 0.),
    "L": ("volume", 1., 0.), "mL": ("volume", .001, 0.), "uL": ("volume", 1e-6, 0.),
    "µL": ("volume", 1e-6, 0.), "μL": ("volume", 1e-6, 0.),
    "g": ("mass", 1., 0.), "mg": ("mass", .001, 0.), "kg": ("mass", 1000., 0.),
    "mol": ("amount", 1., 0.), "mmol": ("amount", .001, 0.),
    "%": ("fraction", .01, 0.), "fraction": ("fraction", 1., 0.),
    "rpm": ("rotation", 1., 0.), "Pa": ("pressure", 1., 0.), "kPa": ("pressure", 1000., 0.),
}


def normalize_quantity(value: float, unit: str | None) -> tuple[str, float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise BenchmarkError("Quantities must contain finite numbers")
    label = _text(unit) if isinstance(unit, str) else ""
    dimension, factor, offset = _UNITS.get(label, (f"literal:{label}", 1., 0.))
    return dimension, float(value) * factor + offset


def _equivalent(reference: Any, prediction: Any, aliases: dict, tolerance: dict, path: str = "") -> bool:
    reference, prediction = _semantic(reference), _semantic(prediction)
    if _is_fact(reference):
        if not _is_fact(prediction):
            return False
        rv, pv = reference["value"], prediction["value"]
        if isinstance(rv, (int, float)) and not isinstance(rv, bool):
            try:
                rd, rn = normalize_quantity(rv, reference.get("unit"))
                pd, pn = normalize_quantity(pv, prediction.get("unit"))
            except (BenchmarkError, TypeError):
                return False
            return rd == pd and math.isclose(rn, pn, rel_tol=tolerance.get("relative", 0.), abs_tol=tolerance.get("absolute", 1e-8))
        return reference.get("unit") == prediction.get("unit") and _equivalent(rv, pv, aliases, tolerance, path)
    if isinstance(reference, dict):
        # Only keys present in the reference object were annotated. Additional
        # prediction properties have no negative label unless covered directly.
        return isinstance(prediction, dict) and reference.keys() <= prediction.keys() and all(_equivalent(v, prediction[k], aliases, tolerance, path + "/" + k) for k, v in reference.items())
    if isinstance(reference, list):
        return isinstance(prediction, list) and len(reference) == len(prediction) and all(_equivalent(a, b, aliases, tolerance, path + "/" + str(i)) for i, (a, b) in enumerate(zip(reference, prediction)))
    if isinstance(reference, str):
        return isinstance(prediction, str) and _identity(reference, aliases, path) == _identity(prediction, aliases, path)
    if isinstance(reference, bool):
        return type(prediction) is bool and reference == prediction
    if isinstance(reference, (int, float)):
        return isinstance(prediction, (int, float)) and not isinstance(prediction, bool) and math.isfinite(reference) and math.isfinite(prediction) and math.isclose(reference, prediction, rel_tol=tolerance.get("relative", 0.), abs_tol=tolerance.get("absolute", 1e-8))
    return reference == prediction


def _items(value: Any) -> list[Any]:
    if value is None or _semantic(value) is None:
        return []
    return [v for v in value if _semantic(v) is not None] if isinstance(value, list) else [value]


def _match_count(reference: list, prediction: list, equals: Callable) -> int:
    """Maximum bipartite match prevents duplicates or greedy tolerance errors."""
    assigned: dict[int, int] = {}
    def visit(i: int, seen: set[int]) -> bool:
        for j, value in enumerate(prediction):
            if j not in seen and equals(reference[i], value):
                seen.add(j)
                if j not in assigned or visit(assigned[j], seen):
                    assigned[j] = i
                    return True
        return False
    return sum(visit(i, set()) for i in range(len(reference)))


def _metrics(counts: Counter) -> dict:
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def adapt_reference(record: dict, *, covered_fields: list[str], annotator_ids: list[str],
                    split: str, source_group_id: str, annotation_status: str = "unverified",
                    source: str | None = None) -> dict:
    """Wrap existing labels without promoting model labels into human truth.

    Callers must explicitly supply independent_human only after verifying the
    external dataset's annotation provenance. Raw input is retained unchanged.
    """
    result = deepcopy(record)
    result["raw_annotation"] = deepcopy(record)
    result["annotation"] = {"status": annotation_status, "annotator_ids": list(annotator_ids),
                            "split": split, "source_group_id": source_group_id,
                            "covered_fields": list(covered_fields), "source": source}
    return result


def evaluate(references: dict | list, predictions: dict | list, *, aliases: dict | None = None,
             tolerances: dict | None = None, schema_validator: Callable | None = None,
             split: str | None = None) -> dict:
    """Score only covered fields with sample/publication association preserved.

    List fields are matched as multisets; ordered operations get an additional
    exact-order score. Cover individual operation pointers to score parameter
    attribution separately from operation recognition. Confidence is not truth.
    """
    refs, preds = _samples(references), _samples(predictions)
    validate_splits(refs)
    for reference in refs:
        annotation = reference.get("annotation", {})
        if annotation.get("status") != "independent_human" or not annotation.get("annotator_ids"):
            raise BenchmarkError("Evaluation requires independent_human references with annotator_ids; model annotations are not ground truth")
        coverage = annotation.get("covered_fields")
        if not isinstance(coverage, list) or not coverage or len(coverage) != len(set(coverage)):
            raise BenchmarkError("Reference needs nonempty, unique covered_fields")
        for path in coverage:
            resolve_pointer(reference, path)
    all_reference_keys = set(_index(refs))
    if split:
        refs = [r for r in refs if r["annotation"]["split"] == split]
        selected_keys = {_key(r) for r in refs}
        preds = [p for p in preds if _key(p) not in all_reference_keys or _key(p) in selected_keys]
    ref_index, pred_index = _index(refs), _index(preds)
    if not refs:
        raise BenchmarkError("No reference records selected")
    aliases, tolerances = aliases or {}, tolerances or {}
    field_counts: dict[str, Counter] = defaultdict(Counter)
    total = Counter()
    sample_reports = []
    schema_failures = []
    extraction_failures = 0
    ordered_correct = ordered_total = complete = 0
    operation_counts = Counter()
    numeric_correct = numeric_total = 0
    for key, reference in ref_index.items():
        prediction = pred_index.get(key)
        invalid = False
        if prediction is None:
            extraction_failures += 1
        elif schema_validator:
            try:
                errors = schema_validator(prediction)
                if errors:
                    invalid = True
                    schema_failures.append({"sample_id": key[1], "errors": errors})
            except Exception as error:
                invalid = True
                schema_failures.append({"sample_id": key[1], "errors": [str(error)]})
        if invalid:
            prediction = None
        sample_counts = Counter()
        fields = {}
        sample_complete = prediction is not None
        for path in reference["annotation"]["covered_fields"]:
            ref_value = resolve_pointer(reference, path)
            pred_value = resolve_pointer(prediction, path) if prediction is not None else None
            expected, actual = _items(ref_value), _items(pred_value)
            equals = lambda a, b: _equivalent(a, b, aliases, tolerances.get(path, {}), path)
            tp = _match_count(expected, actual, equals)
            counts = Counter(tp=tp, fp=len(actual) - tp, fn=len(expected) - tp)
            numeric_expected = [v for v in expected if isinstance((_semantic(v) or {}).get("value"), (int, float))
                                and not isinstance((_semantic(v) or {}).get("value"), bool)] if all(isinstance(_semantic(v), dict) or _semantic(v) is None for v in expected) else []
            if numeric_expected:
                numeric_total += len(numeric_expected)
                numeric_correct += _match_count(numeric_expected, actual, equals)
            sample_counts.update(counts)
            field_counts[path].update(counts)
            fields[path] = _metrics(counts)
            if counts["fp"] or counts["fn"]:
                sample_complete = False
            if isinstance(ref_value, list) and path.rstrip("/").endswith("operations"):
                ordered_total += 1
                reference_labels = [op.get("kind") for op in ref_value if isinstance(op, dict)]
                prediction_labels = [op.get("kind") for op in (pred_value or []) if isinstance(op, dict)] if isinstance(pred_value, (list, type(None))) else []
                recognized = _match_count(reference_labels, prediction_labels, lambda a, b: _equivalent(a, b, aliases, {}, path + "/kind"))
                operation_counts.update(tp=recognized, fp=len(prediction_labels) - recognized, fn=len(reference_labels) - recognized)
                order_ok = _equivalent(reference_labels, prediction_labels, aliases, {}, path + "/kind")
                ordered_correct += order_ok
                fields[path]["order_correct"] = order_ok
                sample_complete = sample_complete and order_ok
        complete += sample_complete
        total.update(sample_counts)
        sample_reports.append({"doi": key[0], "sample_id": key[1], "fields": fields,
                               "complete_recipe": sample_complete, **_metrics(sample_counts)})
    extra = [list(key) for key in pred_index if key not in ref_index]
    # Extra samples are explicit association errors; unannotated publication
    # fields cannot legitimately be called unsupported by partial references.
    metadata = predictions.get("run_metadata", {}) if isinstance(predictions, dict) else {}
    sample_counts = Counter(tp=len(ref_index.keys() & pred_index.keys()), fp=len(extra), fn=len(ref_index.keys() - pred_index.keys()))
    return {"reference_policy": "independent_human_only", "scoring_scope": "covered_fields_only",
            "split": split, "samples_evaluated": len(refs), "micro": _metrics(total),
            "fields": {k: _metrics(v) for k, v in sorted(field_counts.items())},
            "complete_recipe_accuracy": complete / len(refs),
            "complete_recipe_scope": "Reference samples only; consult sample_identification for unexpected predictions",
            "sample_identification": _metrics(sample_counts),
            "sample_identification_scope": "Supplied sample identities; references must enumerate the intended evaluation population",
            "operation_order_accuracy": ordered_correct / ordered_total if ordered_total else None,
            "operation_recognition": _metrics(operation_counts),
            "numerical_value_accuracy": numeric_correct / numeric_total if numeric_total else None,
            "numerical_values_evaluated": numeric_total,
            "numerical_scope": "Directly covered scalar quantity facts; cover numeric leaf pointers for per-parameter analysis",
            "extraction_failures": extraction_failures, "schema_failures": schema_failures,
            "schema_validation_enabled": schema_validator is not None,
            "unexpected_samples": extra,
            "unsupported_claims_in_annotated_fields": total["fp"],
            "unsupported_claim_scope": "Reference disagreement within covered fields; requires adjudication to establish source support",
            "runtime_seconds": metadata.get("runtime_seconds"), "api_cost_usd": metadata.get("api_cost_usd"),
            "samples": sample_reports}


def read_brat(path: str | Path, text_path: str | Path | None = None) -> dict:
    """Lossless BRAT adapter with entity/relation IDs, types, and offsets.

    Does not guess material-to-operation relationships or fabricate complete
    recipes from token labels. A dataset-specific map is required for scoring.
    """
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    result: dict = {"format": "brat", "source": str(path), "raw_annotation": raw,
                    "entities": [], "relations": [], "unmapped_lines": []}
    for line in raw.splitlines():
        parts = line.split("\t")
        if line.startswith("T") and len(parts) == 3:
            entity_id, bounds, text = parts
            label, spans = bounds.split(" ", 1)
            result["entities"].append({"id": entity_id, "label": label,
                "spans": [[int(n) for n in span.split()] for span in spans.split(";")], "text": text})
        elif line.startswith("R") and len(parts) >= 2:
            relation_id, description = parts[:2]
            fields = description.split()
            result["relations"].append({"id": relation_id, "label": fields[0],
                "arguments": dict(arg.split(":", 1) for arg in fields[1:])})
        else:
            result["unmapped_lines"].append(line)
    if text_path:
        result["source_text"] = Path(text_path).read_text(encoding="utf-8")
    return result


def read_pcmsp(path: str | Path) -> dict:
    """Preserve PcMSP sentence/token labels and original publication grouping."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {"format": "pcmsp", "source": str(path), "raw_annotation": raw}


def read_lemat_human(path: str | Path) -> dict:
    """Read human-reference files only; never substitute generated result.json."""
    path = Path(path)
    if path.name != "result_human.json":
        raise BenchmarkError("LeMat reference adapter accepts result_human.json only")
    return {"format": "lemat_human", "source": str(path),
            "raw_annotation": json.loads(path.read_text(encoding="utf-8"))}


def adapt_lemat_human(path: str | Path, *, split: str, annotator_ids: list[str],
                     annotation_status: str = "unverified", operation_aliases: dict | None = None) -> list[dict]:
    """Project published human_recipe fields to common, source-preserving records.

    No evaluation/LLM judging fields are imported. This is a recipe annotation
    adapter, not a claim that target_compound proves experimentally formed phase.
    Null/absent fields have no assumed negative labels. Publication grouping uses
    the supplied paper_id until an independently checked DOI crosswalk exists.
    """
    document = read_lemat_human(path)["raw_annotation"]
    operation_aliases = operation_aliases or {}
    paper_id = document["paper_id"]
    result = []
    def fact(value, unit=None):
        return {"value": value, "unit": unit, "status": "reported", "confidence": None, "evidence_ids": []}
    for index, material in enumerate(document.get("materials", [])):
        recipe = material.get("human_recipe")
        if not isinstance(recipe, dict):
            continue
        sample = {"sample_id": f"lemat:{paper_id}:{index}", "sample_label": material.get("material_name"),
                  "material": {}, "operations": [], "precursors": []}
        coverage = []
        if recipe.get("target_compound") is not None:
            sample["material"]["composition"] = fact(recipe["target_compound"])
            coverage.append("/material/composition")
        if recipe.get("synthesis_method") is not None:
            sample["synthesis_method"] = fact(recipe["synthesis_method"])
            coverage.append("/synthesis_method")
        for precursor in recipe.get("starting_materials", []):
            projected = {"name": fact(precursor["name"])} if precursor.get("name") is not None else {}
            if precursor.get("amount") is not None:
                projected["amount"] = fact(precursor["amount"], precursor.get("unit"))
            if projected:
                sample["precursors"].append(projected)
        if sample["precursors"]:
            coverage.append("/precursors")
        for number, step in enumerate(recipe.get("steps", []), 1):
            action = step.get("action")
            if action is None:
                continue
            operation = {"operation_id": f"op{number}", "sequence": number,
                         "kind": operation_aliases.get(action, action), "parameters": {}}
            conditions = step.get("conditions") or {}
            for field, unit_field in (("temperature", "temp_unit"), ("duration", "time_unit"), ("pressure", "pressure_unit"), ("atmosphere", None)):
                if conditions.get(field) is not None:
                    operation["parameters"][field] = fact(conditions[field], conditions.get(unit_field) if unit_field else None)
            sample["operations"].append(operation)
        if sample["operations"]:
            coverage.append("/operations")
        adapted = adapt_reference(sample, covered_fields=coverage, annotator_ids=annotator_ids,
            split=split, source_group_id=paper_id, annotation_status=annotation_status, source=str(path))
        adapted["raw_annotation"] = deepcopy(material)
        adapted["source_paper_url"] = document.get("paper_url")
        result.append(adapted)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--prediction-schema", choices=["synthesis"],
                        help="Validate each prediction against the production synthesis schema")
    parser.add_argument("--sample-crosswalk", type=Path,
                        help="Explicit one-to-one predicted/reference sample IDs, grouped by DOI")
    args = parser.parse_args(argv)
    references = json.loads(args.references.read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if args.sample_crosswalk:
        predictions = align_prediction_samples(predictions, json.loads(args.sample_crosswalk.read_text(encoding="utf-8")))
    validator = None
    if args.prediction_schema:
        from .validation import schema_errors
        if not isinstance(predictions, dict) or "samples" not in predictions:
            raise BenchmarkError("Synthesis schema validation requires the full prediction envelope")
        parent = {key: value for key, value in predictions.items() if key != "run_metadata"}
        validator = lambda sample: schema_errors(dict(parent, samples=[{
            key: value for key, value in sample.items()
            if key not in {"publication", "annotation", "raw_annotation"}}]))
    report = evaluate(references, predictions, split=args.split, schema_validator=validator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
