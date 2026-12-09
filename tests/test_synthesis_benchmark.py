from copy import deepcopy
import json

import pytest

from literature_agent.synthesis.benchmark import (
    BenchmarkError, adapt_lemat_human, adapt_reference, align_prediction_samples,
    evaluate, main, normalize_quantity, read_brat, read_lemat_human, validate_splits,
)


def fact(value, unit=None):
    return {"value": value, "unit": unit, "confidence": .8, "evidence_ids": ["e1"], "status": "reported"}


def record(sample_id="film-1", doi="10.1000/example", split="development"):
    return {"sample_id": sample_id, "publication": {"doi": doi},
            "annotation": {"status": "independent_human", "annotator_ids": ["annotator-A"],
                           "split": split, "covered_fields": ["/material/composition", "/temperature"]},
            "material": {"composition": fact("PbI2")}, "temperature": fact(100, "°C")}


def test_units_and_aliases_and_partial_field_coverage():
    reference = record()
    prediction = deepcopy(reference)
    prediction["publication"]["doi"] = "https://doi.org/10.1000/EXAMPLE"
    prediction["temperature"] = fact(373.15, "K")
    prediction["material"]["composition"] = fact("lead iodide")
    prediction["unannotated_optical_bandgap"] = fact(2.5, "eV")
    result = evaluate([reference], [prediction], aliases={"lead iodide": "PbI2"})
    assert result["micro"]["f1"] == 1
    assert result["complete_recipe_accuracy"] == 1
    assert "/unannotated_optical_bandgap" not in result["fields"]


def test_no_absence_of_annotation_penalty_but_covered_absence_is_negative():
    reference, prediction = record(), record()
    reference["annotation"]["covered_fields"].append("/plqy")
    prediction["plqy"] = fact(90, "%")
    result = evaluate([reference], [prediction])
    assert result["fields"]["/plqy"]["fp"] == 1
    assert result["unsupported_claims_in_annotated_fields"] == 1
    assert result["complete_recipe_accuracy"] == 0


def test_model_pilot_cannot_be_promoted_to_human_truth():
    reference = record()
    reference["annotation"]["status"] = "model_generated"
    with pytest.raises(BenchmarkError, match="independent_human"):
        evaluate([reference], [record()])
    reference["annotation"]["status"] = "independent_human"
    reference["annotation"]["annotator_ids"] = []
    with pytest.raises(BenchmarkError, match="annotator_ids"):
        evaluate([reference], [record()])


def test_split_leakage_is_detected_across_doi_and_aliases():
    first, second = record(), record("film-2", "https://doi.org/10.1000/EXAMPLE", "test")
    with pytest.raises(BenchmarkError, match="overlap"):
        validate_splits([first, second])
    second["publication"]["doi"] = "10.2000/other"
    first["annotation"]["source_group_id"] = second["annotation"]["source_group_id"] = "same-arxiv-paper"
    with pytest.raises(BenchmarkError, match="overlap"):
        validate_splits([first, second])


def test_samples_cannot_exchange_conditions():
    refs = [record("a"), record("b")]
    refs[1]["temperature"] = fact(150, "°C")
    preds = deepcopy(refs)
    preds[0]["temperature"], preds[1]["temperature"] = preds[1]["temperature"], preds[0]["temperature"]
    result = evaluate(refs, preds)
    assert result["fields"]["/temperature"]["tp"] == 0
    assert result["fields"]["/temperature"]["fp"] == 2
    assert result["complete_recipe_accuracy"] == 0


def test_operation_recognition_order_and_parameter_association():
    reference = record()
    reference["annotation"]["covered_fields"] = ["/operations"]
    reference["operations"] = [{"operation_id": "r1", "sequence": 1, "kind": "mix", "parameters": {"duration": fact(1, "min")}},
                                {"operation_id": "r2", "sequence": 2, "kind": "anneal", "parameters": {"temperature": fact(100, "°C")}}]
    prediction = deepcopy(reference)
    prediction["operations"].reverse()
    result = evaluate([reference], [prediction])
    assert result["micro"]["f1"] == 1
    assert result["operation_order_accuracy"] == 0
    assert result["complete_recipe_accuracy"] == 0
    prediction = deepcopy(reference)
    prediction["operations"][0]["parameters"], prediction["operations"][1]["parameters"] = prediction["operations"][1]["parameters"], prediction["operations"][0]["parameters"]
    result = evaluate([reference], [prediction])
    assert result["micro"]["tp"] == 0


def test_measurement_value_does_not_hide_kind_conditions_or_phase_association():
    reference = record()
    reference["annotation"]["covered_fields"] = ["/optical_measurements"]
    reference["optical_measurements"] = [{"measurement_id": "r1", "kind": "pl_peak", "value": fact(520, "nm"),
                                         "conditions": {"temperature": fact(300, "K")}, "phase_ids": ["phase-A"]}]
    for field, replacement in [("kind", "absorption_peak"), ("conditions", {"temperature": fact(77, "K")}), ("phase_ids", ["phase-B"])]:
        prediction = deepcopy(reference)
        prediction["optical_measurements"][0][field] = replacement
        result = evaluate([reference], [prediction])
        assert result["micro"]["tp"] == 0
        assert result["complete_recipe_accuracy"] == 0


def test_missing_prediction_and_schema_failure_are_counted():
    result = evaluate([record()], [])
    assert result["extraction_failures"] == 1
    assert result["micro"]["fn"] == 2
    result = evaluate([record()], [record()], schema_validator=lambda _: ["bad sample schema"])
    assert len(result["schema_failures"]) == 1
    assert result["micro"]["fn"] == 2
    assert result["complete_recipe_accuracy"] == 0


def test_duplicates_cannot_inflate_precision_and_identity_case_is_preserved():
    reference = record()
    reference["annotation"]["covered_fields"] = ["/precursors"]
    reference["precursors"] = [fact("Co")]
    prediction = deepcopy(reference)
    prediction["precursors"] = [fact("Co"), fact("CO")]
    result = evaluate([reference], [prediction])
    assert result["micro"]["tp"] == 1
    assert result["micro"]["fp"] == 1
    with pytest.raises(BenchmarkError, match="Duplicate"):
        evaluate([record(), record()], [record()])


def test_smiles_aromaticity_and_formula_case_are_preserved_by_field_path():
    reference, prediction = record(), record()
    reference["annotation"]["covered_fields"] = ["/spacers"]
    reference["spacers"] = [{"smiles": fact("C1(CCCCC1)O")}]
    prediction["spacers"] = [{"smiles": fact("c1(ccccc1)O")}]
    result = evaluate([reference], [prediction])
    assert result["micro"]["tp"] == 0
    reference["spacers"] = [{"formula": fact("Co0.5O")}]
    prediction["spacers"] = [{"formula": fact("CO0.5O")}]
    assert evaluate([reference], [prediction])["micro"]["tp"] == 0


def test_unexpected_samples_have_explicit_sample_precision_penalty():
    refs, preds = [record()], [record(), record("extra")]
    report = evaluate(refs, preds)
    assert report["sample_identification"]["precision"] == .5
    assert report["complete_recipe_accuracy"] == 1
    assert "Reference samples only" in report["complete_recipe_scope"]


def test_numeric_tolerances_never_allow_cross_dimension_matching():
    reference, prediction = record(), record()
    prediction["temperature"] = fact(100, "min")
    result = evaluate([reference], [prediction], tolerances={"/temperature": {"absolute": 10000}})
    assert result["fields"]["/temperature"]["tp"] == 0
    assert normalize_quantity(0.05, "M") == normalize_quantity(50, "mM")
    assert normalize_quantity(1, "h") == normalize_quantity(60, "min")
    with pytest.raises(BenchmarkError):
        normalize_quantity(float("nan"), "nm")


def test_unit_tolerance_matching_is_maximal_not_greedy():
    reference = record()
    reference["annotation"]["covered_fields"] = ["/values"]
    reference["values"] = [fact(1, "eV"), fact(2, "eV")]
    prediction = deepcopy(reference)
    prediction["values"] = [fact(1.5, "eV"), fact(.5, "eV")]
    result = evaluate([reference], [prediction], tolerances={"/values": {"absolute": .6}})
    assert result["micro"]["f1"] == 1


def test_adapter_retains_raw_input_and_defaults_to_unverified():
    original = record()
    adapted = adapt_reference(original, covered_fields=["/temperature"], annotator_ids=["a"], split="development", source_group_id="p1")
    assert adapted["raw_annotation"] == original
    assert adapted["annotation"]["status"] == "unverified"
    adapted["raw_annotation"]["sample_id"] = "modified"
    assert original["sample_id"] == "film-1"


def test_lossless_external_adapters(tmp_path):
    ann = tmp_path / "sample.ann"
    ann.write_text("T1\tMaterial 0 4;5 8\tlead iodide\nR1\tinput Arg1:T1 Arg2:T2\nA1\tUnmapped T1 yes\n", encoding="utf-8")
    result = read_brat(ann)
    assert result["entities"][0]["spans"] == [[0, 4], [5, 8]]
    assert result["relations"][0]["arguments"] == {"Arg1": "T1", "Arg2": "T2"}
    assert result["unmapped_lines"] == ["A1\tUnmapped T1 yes"]
    raw = tmp_path / "result.json"
    raw.write_text("{}", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="human"):
        read_lemat_human(raw)


def test_lemat_adapter_projects_human_recipe_and_excludes_judges(tmp_path):
    original = {"paper_id": "p1", "paper_url": "https://example.invalid/p1", "materials": [{
        "material_name": "sample A", "human_recipe": {"target_compound": "PbI2", "synthesis_method": "precipitation",
        "starting_materials": [{"name": "lead iodide", "amount": .5, "unit": "g", "vendor": "not scored"}],
        "steps": [{"action": "mix", "conditions": {"temperature": 300, "temp_unit": "K", "duration": None}}]},
        "evaluations": {"model_score": 5}}]}
    path = tmp_path / "result_human.json"
    path.write_text(json.dumps(original), encoding="utf-8")
    refs = adapt_lemat_human(path, split="development", annotator_ids=["dataset-team"],
                             annotation_status="independent_human", operation_aliases={"mix": "mixing"})
    assert refs[0]["raw_annotation"] == original["materials"][0]
    assert refs[0]["operations"][0]["kind"] == "mixing"
    assert refs[0]["operations"][0]["parameters"]["temperature"]["unit"] == "K"
    assert "duration" not in refs[0]["operations"][0]["parameters"]
    assert "/outcome" not in refs[0]["annotation"]["covered_fields"]


def test_nested_unannotated_properties_are_ignored():
    reference = record()
    reference["annotation"]["covered_fields"] = ["/precursors"]
    reference["precursors"] = [{"name": fact("lead iodide")}]
    prediction = deepcopy(reference)
    prediction["precursors"][0]["concentration"] = fact(.5, "M")
    assert evaluate([reference], [prediction])["micro"]["f1"] == 1


def test_explicit_sample_crosswalk_preserves_independent_ids_and_rejects_merges():
    refs, preds = [record("human-A")], [record("model-123")]
    mapping = [{"doi": "10.1000/example", "predicted_sample_id": "model-123", "reference_sample_id": "human-A"}]
    aligned = align_prediction_samples(preds, mapping)
    assert evaluate(refs, aligned)["micro"]["f1"] == 1
    assert preds[0]["sample_id"] == "model-123"
    with pytest.raises(BenchmarkError, match="one-to-one"):
        align_prediction_samples(preds, mapping + [{**mapping[0], "predicted_sample_id": "model-other"}])


def test_cli_reports_production_schema_failures(tmp_path):
    references, predictions = tmp_path / "refs.json", tmp_path / "pred.json"
    output = tmp_path / "report.json"
    references.write_text(json.dumps([record()]), encoding="utf-8")
    predictions.write_text(json.dumps({"publication": {"doi": "10.1000/example"}, "samples": [record()]}), encoding="utf-8")
    main([str(references), str(predictions), "--output", str(output), "--prediction-schema", "synthesis"])
    report = json.loads(output.read_text())
    assert len(report["schema_failures"]) == 1


def test_cli_validates_valid_production_envelope_without_inherited_metadata_errors(tmp_path):
    references, predictions = tmp_path / "refs.json", tmp_path / "pred.json"
    output = tmp_path / "report.json"
    reference = record()
    reference["annotation"]["covered_fields"] = ["/material/composition"]
    sample = {"sample_id": "film-1", "sample_label": "film-1", "material": {"composition": fact("PbI2")},
              "route": fact("unknown"), "operations": [],
              "outcome": {"classification": "missing_experimental_evidence", "evidence_ids": []}, "evidence": []}
    envelope = {"schema_version": "1.0.0", "mode": "hybrid_perovskite_synthesis",
                "publication": {"doi": "10.1000/example"}, "documents": [], "samples": [sample],
                "annotation_status": "model_generated_unverified"}
    references.write_text(json.dumps([reference]), encoding="utf-8")
    predictions.write_text(json.dumps(envelope), encoding="utf-8")
    main([str(references), str(predictions), "--output", str(output), "--prediction-schema", "synthesis"])
    report = json.loads(output.read_text())
    assert report["schema_validation_enabled"]
    assert report["schema_failures"] == []
    assert report["micro"]["f1"] == 1


def test_split_selection_does_not_label_other_split_predictions_unexpected():
    refs = [record(), record("held-out", "10.1000/another", "test")]
    result = evaluate(refs, deepcopy(refs), split="development")
    assert result["samples_evaluated"] == 1
    assert result["unexpected_samples"] == []


def test_document_publication_is_inherited_by_samples_without_mutation():
    ref, pred = record(), record()
    ref.pop("publication")
    pred.pop("publication")
    result = evaluate({"publication": {"doi": "10.1000/doc"}, "samples": [ref]},
                      {"publication": {"doi": "https://doi.org/10.1000/DOC"}, "samples": [pred]})
    assert result["micro"]["f1"] == 1
    assert result["samples"][0]["doi"] == "10.1000/doc"
    assert "publication" not in ref


def test_run_metadata_and_empty_metric_denominators_remain_honest():
    ref = record()
    ref["annotation"]["covered_fields"] = ["/known_absent"]
    result = evaluate([ref], {"samples": [deepcopy(ref)], "run_metadata": {"runtime_seconds": 2.4, "api_cost_usd": 0}})
    assert result["micro"]["f1"] is None
    assert result["runtime_seconds"] == 2.4
    assert result["api_cost_usd"] == 0
