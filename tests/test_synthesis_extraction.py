from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path

import pytest

from literature_agent.domain_pack import load_structured_output_contract
from literature_agent.synthesis.pipeline import assemble, envelope, evidence_catalog, export_sqlite, extract_to_directory
from literature_agent.synthesis.schema import PACK_PATH, SCHEMA_PATH, build_schema
from literature_agent.synthesis.validation import explicit_synthesis_failure, schema_errors, source_numbers, unit_in_quote, validate_sample
from scripts.source_first_device_extraction import SourceError, load_bundle, sha256_file


SOURCE = ("PEA2PbI4 film A was spin coated from DMF at 4000 rpm, then annealed at 100 °C for 10 min.\n"
          "XRD confirmed the layered PEA2PbI4 phase in film A. The optical bandgap of film A was 2.4 eV.\n"
          "Film B was annealed at 80 °C for 20 min and contained a competing PbI2 phase.\n"
          "Film C synthesis did not yield the targeted layered phase.\n")


def fact(value, evidence="e1", unit=None, status="reported"):
    return {"value": value, "unit": unit, "status": status, "confidence": 0.8,
            "evidence_ids": [evidence] if evidence else []}


def sample(label="film A"):
    return {"sample_id": label, "sample_label": label,
            "route": fact("solution_processed_thin_film", status="inferred"),
            "material": {"composition": fact("PEA2PbI4")},
            "operations": [{"operation_id": "spin", "sequence": 1, "kind": "deposition",
                            "parameters": {"spin_speed": fact(4000, unit="rpm")}},
                           {"operation_id": "anneal", "sequence": 2, "kind": "annealing",
                            "parameters": {"temperature": fact(100, unit="°C"), "duration": fact(10, unit="min")}}],
            "optical_measurements": [{"measurement_id": "gap", "kind": "bandgap", "value": fact(2.4, "e2", "eV")}],
            "outcome": {"classification": "successful_synthesis", "evidence_ids": ["e2"]},
            "evidence": [{"evidence_id": "e1", "document_id": "main", "quote": SOURCE.splitlines()[0]},
                         {"evidence_id": "e2", "document_id": "main", "quote": SOURCE.splitlines()[1]}]}


def bundle_at(tmp_path, text=SOURCE):
    source = tmp_path / "paper.txt"
    source.write_text(text, encoding="utf-8")
    manifest = {"publication": {"doi": "10.1234/test", "title": "Synthetic test fixture, not a publication"},
                "documents": [{"id": "main", "kind": "main_text", "path": "paper.txt", "sha256": sha256_file(source),
                               "retrieval_status": "retrieved", "url": "https://example.invalid/fixture"}]}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return load_bundle(manifest, manifest_dir=tmp_path), manifest_path


def test_shipped_schema_and_domain_contract_are_consistent():
    assert json.loads(SCHEMA_PATH.read_text(encoding="utf-8")) == build_schema()
    contract = load_structured_output_contract(PACK_PATH)
    assert contract.pack_id == "hybrid_perovskite_synthesis"
    assert "synthesis_samples" in contract.fields


def test_two_experiments_remain_separate_with_order_and_evidence(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    first = sample()
    second = sample("film B")
    second["operations"] = [{"operation_id": "anneal", "sequence": 1, "kind": "annealing",
                             "parameters": {"temperature": fact(80, "b", "°C"), "duration": fact(20, "b", "min")}}]
    second["material"] = {}
    second["optical_measurements"] = []
    second["route"] = fact("unknown", None, status="missing")
    second["outcome"] = {"classification": "competing_phase_formation", "evidence_ids": ["b"]}
    second["evidence"] = [{"evidence_id": "b", "document_id": "main", "quote": SOURCE.splitlines()[2]}]
    result = assemble(bundle, {"document": {"samples": [first, second]}})
    assert not result["rejected_samples"]
    samples = result["extraction"]["samples"]
    assert len(samples) == 2
    assert samples[0]["operations"][1]["parameters"]["temperature"]["value"] == 100
    assert samples[1]["operations"][0]["parameters"]["temperature"]["value"] == 80
    assert samples[0]["sample_id"] != samples[1]["sample_id"]
    assert samples[0]["review_status"] == "needs_review"
    assert bundle["documents"][0]["text"][samples[0]["evidence"][1]["start"]:samples[0]["evidence"][1]["end"]] == SOURCE.splitlines()[1]


@pytest.mark.parametrize("classification", ["missing_experimental_evidence", "documented_unsuccessful_synthesis"])
def test_missing_is_not_failed_synthesis(tmp_path, classification):
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    item["outcome"] = {"classification": classification, "evidence_ids": []}
    _, errors = validate_sample(item, bundle)
    assert bool(errors) == (classification == "documented_unsuccessful_synthesis")


def test_documented_negative_requires_explicit_source(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    item["outcome"] = {"classification": "documented_unsuccessful_synthesis", "evidence_ids": ["neg"]}
    item["evidence"].append({"evidence_id": "neg", "document_id": "main", "quote": SOURCE.splitlines()[3]})
    assert not validate_sample(item, bundle)[1]
    item["outcome"]["evidence_ids"] = ["e2"]
    assert "negative_result_not_explicit" in {issue["code"] for issue in validate_sample(item, bundle)[1]}


@pytest.mark.parametrize("mutation,code", [
    (lambda s: s["evidence"][0].update(quote="The film was annealed at 999 °C."), "quote_not_found"),
    (lambda s: s["operations"][1]["parameters"]["temperature"].update(value=999), "number_not_in_evidence"),
    (lambda s: s["operations"][1].update(sequence=1), "operation_order"),
    (lambda s: s["evidence"][0].update(page=9), "unverifiable_page"),
    (lambda s: s["material"]["composition"].update(evidence_ids=["invented"]), "dangling_evidence"),
    (lambda s: s["optical_measurements"][0].update(phase_ids=["absent"]), "dangling_phase"),
    (lambda s: s["operations"][1]["parameters"]["temperature"].update(unit="K"), "unit_not_in_evidence"),
    (lambda s: s["operations"][1]["parameters"]["temperature"].update(value="9999"), "numeric_string"),
])
def test_unsupported_claims_rejected(tmp_path, mutation, code):
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    mutation(item)
    assert code in {issue["code"] for issue in validate_sample(item, bundle)[1]}


def test_nominal_material_does_not_create_an_observed_phase(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    result = assemble(bundle, {"document": {"samples": [sample()]}})["extraction"]
    assert not result["samples"][0].get("observed_phases")
    assert not result["samples"][0].get("computational_links")


def test_computed_optics_are_rejected(tmp_path):
    text = SOURCE + "DFT calculated bandgap of PEA2PbI4 was 2.4 eV.\n"
    bundle, _ = bundle_at(tmp_path, text)
    item = sample()
    item["evidence"][1]["quote"] = text.splitlines()[-1]
    assert "computed_optical_evidence" in {issue["code"] for issue in validate_sample(item, bundle)[1]}


def test_hash_mismatch_fails_before_output(tmp_path):
    _, manifest = bundle_at(tmp_path)
    (tmp_path / "paper.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(SourceError, match="SHA-256 mismatch"):
        extract_to_directory(manifest, tmp_path / "out", mode="prepare")
    assert not (tmp_path / "out").exists()


def test_pipeline_replay_and_sqlite_preserve_records_and_raw_responses(tmp_path):
    _, manifest = bundle_at(tmp_path)
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps({"samples": [sample()]}), encoding="utf-8")
    output = tmp_path / "out"
    database = tmp_path / "synthesis.sqlite"
    summary = extract_to_directory(manifest, output, mode="responses", responses_path=responses, sqlite_path=database)
    assert summary["status"] == "complete_for_review"
    assert summary["model_calls"] == summary["approved_additions"] == 0
    result = json.loads((output / "extraction.json").read_text(encoding="utf-8"))
    assert not schema_errors(result)
    assert result["annotation_status"] == "model_assisted_unverified"
    assert (output / "responses.original.json").exists()
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT count(*) FROM synthesis_samples").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM synthesis_evidence").fetchone()[0] == 2
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name LIKE '%device%'").fetchall()
    with pytest.raises(SourceError, match="NEW directory"):
        extract_to_directory(manifest, output, mode="prepare")
    with pytest.raises(SourceError, match="NEW file"):
        export_sqlite(database, result)


def test_model_and_schema_failures_are_reported_with_noncomplete_status(tmp_path):
    _, manifest = bundle_at(tmp_path)
    def fail(_request):
        return {"parse_error": "output token limit"}
    summary = extract_to_directory(manifest, tmp_path / "model_failure", mode="local", transport=fail)
    assert summary["status"] == "partial_for_review"
    assert summary["request_failures"] == 1
    assert not summary["coverage"]["response_coverage_complete"]
    replay = tmp_path / "bad.json"
    replay.write_text(json.dumps({"samples": [{"sample_id": "bad"}]}), encoding="utf-8")
    summary = extract_to_directory(manifest, tmp_path / "schema_failure", mode="responses", responses_path=replay)
    assert summary["rejected_samples"] == 1
    assert summary["status"] == "partial_for_review"


def test_missing_chunk_response_is_never_complete(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    result = assemble(bundle, {})
    assert result["status"] == "partial_for_review"
    assert result["coverage"]["missing_chunks"] == ["chunk_0001"]


def test_bibliography_is_not_extraction_evidence(tmp_path):
    bundle, _ = bundle_at(tmp_path, SOURCE + "References\nOther films had a bandgap of 9.9 eV.\n")
    item = sample()
    item["evidence"][1]["quote"] = "Other films had a bandgap of 9.9 eV."
    item["optical_measurements"][0]["value"]["value"] = 9.9
    assert "quote_not_found" in {issue["code"] for issue in validate_sample(item, bundle)[1]}


def test_chunk_boundaries_prevent_cross_chunk_quotes(tmp_path):
    bundle, _ = bundle_at(tmp_path, "introductory text " * 400 + "\n" + SOURCE)
    result = assemble(bundle, {"chunk_0001": {"samples": [sample()]}})
    assert not result["extraction"]["samples"]
    assert result["rejected_samples"]


def test_numeric_lexer_accepts_source_units_and_grouping_without_formula_digits():
    assert source_numbers("0.5M at 4,000 rpm for 10min; PbI2 then 2.4eV") == [0.5, 4000, 10, 2.4]


def test_failure_language_requires_formation_rather_than_missing_measurement():
    assert not explicit_synthesis_failure("We did not measure photoluminescence of the film.")
    assert not explicit_synthesis_failure("The solar cell failed during an electrical stability measurement.")
    assert not explicit_synthesis_failure("No formation energy was computed in this study.")
    assert explicit_synthesis_failure("The 2D perovskite cannot be formed.")
    assert explicit_synthesis_failure("The treatment did not lead to the formation of 2D perovskite.")


def test_unverified_dft_link_cannot_be_confirmed(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    item["computational_links"] = [{"structure_id": "invented_DFT", "source": "invented",
                                    "match_status": "confirmed", "comparison_basis": ["composition", "protonation", "layer_number", "crystal_structure"],
                                    "evidence_ids": []}]
    codes = {issue["code"] for issue in validate_sample(item, bundle)[1]}
    assert {"missing_evidence", "unverified_structure_match"} <= codes


def test_mixed_phase_structure_requires_phase_association(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    item["observed_phases"] = [{"phase_id": "p1", "identity": fact("PEA2PbI4")},
                               {"phase_id": "p2", "identity": fact("PbI2")}]
    item["structure"] = {"space_group": fact("P1")}
    assert "ambiguous_structure_phase" in {issue["code"] for issue in validate_sample(item, bundle)[1]}
    item["structure"]["phase_ids"] = ["p1"]
    assert not validate_sample(item, bundle)[1]


def test_source_passage_ids_bind_exact_text_without_model_quotes(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    chunk = bundle["chunks"][0]
    catalog = evidence_catalog(chunk)
    refs = list(catalog)
    item = sample()
    item.pop("evidence")
    for field in [item["route"], item["material"]["composition"], *item["operations"][0]["parameters"].values(),
                  *item["operations"][1]["parameters"].values()]:
        field["evidence_ids"] = [refs[0]]
    # A distinct optical sentence and phase-confirmation sentence have their own IDs.
    item["optical_measurements"][0]["value"]["evidence_ids"] = [refs[2]]
    item["outcome"]["evidence_ids"] = [refs[1]]
    result = assemble(bundle, {chunk["chunk_id"]: {"samples": [item]}})
    assert not result["rejected_samples"]
    for evidence in result["extraction"]["samples"][0]["evidence"]:
        assert SOURCE[evidence["start"]:evidence["end"]] == evidence["quote"]
    item["material"]["composition"]["evidence_ids"] = ["invented_source_id"]
    result = assemble(bundle, {chunk["chunk_id"]: {"samples": [item]}})
    assert result["rejected_samples"]


def test_rpm_cannot_be_a_temperature_despite_exact_source_quote(tmp_path):
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    item["operations"][0]["parameters"] = {"temperature": fact(4000, unit="rpm")}
    assert "unit_dimension" in {issue["code"] for issue in validate_sample(item, bundle)[1]}


def test_native_model_path_binds_source_evidence_and_exports(tmp_path):
    bundle, manifest = bundle_at(tmp_path)
    catalog = evidence_catalog(bundle["chunks"][0])
    spin = next(key for key, item in catalog.items() if "4000 rpm" in item["quote"])
    phase = next(key for key, item in catalog.items() if "XRD confirmed" in item["quote"])
    gap = next(key for key, item in catalog.items() if "2.4 eV" in item["quote"])
    predicted = sample()
    predicted.pop("evidence")
    from literature_agent.synthesis.validation import iter_facts
    for _, value in iter_facts(predicted):
        value["evidence_ids"] = [gap if value["evidence_ids"] == ["e2"] else spin]
    predicted["outcome"]["evidence_ids"] = [phase]
    def transport(request):
        assert isinstance(request["format"], dict)
        assert "source_passages" in json.loads(request["messages"][1]["content"])
        return {"parsed": {"samples": [predicted]}, "response_envelope": {"done_reason": "stop"}}
    summary = extract_to_directory(manifest, tmp_path / "native", mode="local", transport=transport)
    assert summary["status"] == "complete_for_review"
    assert summary["samples_for_review"] == 1
    extraction = json.loads((tmp_path / "native/extraction.json").read_text(encoding="utf-8"))
    assert extraction["annotation_status"] == "model_generated_unverified"


def test_real_paper_unit_typography_and_nonfinite_confidence(tmp_path):
    assert unit_in_quote("degC", "heated at 100 ° C")
    assert unit_in_quote("uL", "dispensed 200 μl")
    assert unit_in_quote("mg/mL", "a concentration of 10 mg/ml")
    assert unit_in_quote("uL/mL", "10 uL mL −1")
    bundle, _ = bundle_at(tmp_path)
    item = sample()
    item["route"]["confidence"] = float("nan")
    assert "nonfinite_value" in {issue["code"] for issue in schema_errors(envelope(bundle, [item], "model_generated_unverified"))}


def test_explicitly_ambiguous_temperature_unit_is_preserved(tmp_path):
    text = SOURCE + "The hotplate was set to 58 degrees for 10 min.\n"
    bundle, _ = bundle_at(tmp_path, text)
    item = sample()
    item["evidence"].append({"evidence_id": "amb", "document_id": "main", "quote": text.splitlines()[-1]})
    item["operations"][1]["parameters"]["temperature"] = fact(58, "amb", "degrees (unit unspecified)", status="ambiguous")
    assert not validate_sample(item, bundle)[1]
