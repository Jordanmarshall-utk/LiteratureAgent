import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import source_first_device_extraction as extraction


FIXTURE = Path(__file__).parent / "fixtures" / "cssc71029_source_excerpt.json"


class SourceFirstExtractionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        text = "Abstract\n" + self.fixture["sam_quote"] + "\nResults and Discussion\n" + self.fixture["composition_quote"] + ".\n" + self.fixture["performance_quote"] + "\nReferences\n" + self.fixture["reference_title"] + "\n"
        self.source = self.root / "article.txt"
        self.source.write_text(text, encoding="utf-8")
        self.manifest = {"publication": {"doi": self.fixture["doi"], "title": "Retained source canary", "year": 2026},
                         "documents": [{"id": "main", "kind": "main_text", "path": str(self.source), "sha256": extraction.sha256_file(self.source), "retrieval_status": "retrieved"},
                                       {"id": "linked_si", "kind": "supplementary", "retrieval_status": "not_retrieved", "url": "retained link; no local content"}]}
        self.bundle = extraction.load_bundle(self.manifest, manifest_dir=self.root)
        self.chunk = self.bundle["chunks"][0]

    def payload(self):
        quote = self.fixture["performance_quote"]
        return {"samples": [{"label": label, "record_kind": "device_configuration", "quote": quote} for label in self.fixture["expected_source_configurations"]],
                "claims": [{"sample_label": label, "scope": "sample", "field": "JV_default_PCE", "value": value,
                            "measurement_kind": "champion_jv", "layer_role": "device", "quote": quote}
                           for label, value in self.fixture["expected_source_configurations"].items()]}

    def test_four_reported_champion_configurations_survive_without_generated_ids(self):
        result = extraction.assemble_responses(self.bundle, {self.chunk["chunk_id"]: self.payload()})
        records = {row["Ref_internal_sample_id"]: row for row in result["records"]}
        self.assertEqual(set(records), {"SNA", "SA", "ENA", "EA"})
        for label, value in self.fixture["expected_source_configurations"].items():
            self.assertEqual(records[label]["JV_default_PCE"], value)
            self.assertEqual(records[label]["_measurement_kind_JV_default_PCE"], "champion_jv")
            self.assertEqual(records[label]["_lit_agent_confidence_status"], "needs_review")
            self.assertNotIn("JV_default_Voc", records[label])
        self.assertEqual(result["approved_broad_additions"], 0)
        self.assertFalse(result["physical_device_uniqueness_established"])
        self.assertEqual(result["unavailable_sources"], ["linked_si"])

    def test_swapped_sample_targets_rejected_not_backfilled(self):
        payload = self.payload()
        payload["claims"][0]["value"] = 22.04
        result = extraction.assemble_responses(self.bundle, {self.chunk["chunk_id"]: payload})
        sna = next(row for row in result["records"] if row["Ref_internal_sample_id"] == "SNA")
        self.assertNotIn("JV_default_PCE", sna)
        self.assertIn("pce_sample_value_pair_requires_explicit_binding_review", result["observations"][0]["issues"])

    def test_sam_annealing_cannot_populate_absorber_temperature(self):
        claim = {"sample_label": "", "scope": "study_shared", "field": "Perovskite_deposition_thermal_annealing_temperature",
                 "value": 100, "measurement_kind": "context", "layer_role": "absorber", "quote": self.fixture["sam_quote"]}
        _, issues = extraction.validate_claim(claim, self.chunk, {"SNA", "SA", "ENA", "EA"})
        self.assertIn("sam_or_htl_processing_is_not_absorber_processing", issues)

    def test_bibliography_is_not_experimental_evidence(self):
        self.assertNotIn(self.fixture["reference_title"], self.chunk["text"])
        claim = {"sample_label": "", "scope": "study_shared", "field": "Perovskite_deposition_procedure", "value": "Sequential Deposition",
                 "measurement_kind": "context", "layer_role": "absorber", "quote": self.fixture["reference_title"]}
        _, issues = extraction.validate_claim(claim, self.chunk, set())
        self.assertIn("quote_not_exactly_in_analyzed_source_chunk", issues)
        self.assertIsNotNone(self.bundle["segments"][0]["excluded_bibliography_span"])

    def test_explicit_composition_shared_context_does_not_invent_other_features(self):
        payload = self.payload()
        payload["claims"].append({"sample_label": "", "scope": "study_shared", "field": "Perovskite_composition_short_form",
                                  "value": "Cs0.17FA0.83Pb(I0.83Br0.17)3", "measurement_kind": "context", "layer_role": "absorber",
                                  "quote": self.fixture["composition_quote"]})
        result = extraction.assemble_responses(self.bundle, {self.chunk["chunk_id"]: payload})
        self.assertTrue(all(row["Perovskite_composition_short_form"] == "Cs0.17FA0.83Pb(I0.83Br0.17)3" for row in result["records"]))
        self.assertTrue(all("Perovskite_deposition_thermal_annealing_atmosphere" not in row for row in result["records"]))

    def test_explicit_appended_si_survives_main_bibliography_removal(self):
        text = "Results\nMain experimental result.\nReferences\nExcluded title.\n[SUPPLEMENTARY SOURCE: experiment.pdf]\nExperimental methods\nSI sentinel content is retained.\nReferences\nSI cited title."
        segments = extraction.source_segments(text, {"id": "combined", "kind": "main_text"})
        self.assertEqual([segment["kind"] for segment in segments], ["main_text", "supplementary"])
        self.assertIn("SI sentinel", segments[1]["text"])
        self.assertNotIn("Excluded title", segments[0]["text"])
        self.assertNotIn("SI cited title", segments[1]["text"])

    def test_all_chunks_including_separate_si_have_explicit_source_coverage(self):
        si = self.root / "si.txt"
        si.write_text("Experimental methods\n" + "SI data. " * 1500, encoding="utf-8")
        self.manifest["documents"][1] = {"id": "si", "kind": "supplementary", "path": str(si), "sha256": extraction.sha256_file(si), "retrieval_status": "retrieved"}
        bundle = extraction.load_bundle(self.manifest, manifest_dir=self.root)
        self.assertTrue(any(chunk["source_id"] == "si" for chunk in bundle["chunks"]))
        self.assertEqual(sum(chunk["end"] - chunk["start"] for chunk in bundle["chunks"]), sum(len(segment["text"]) for segment in bundle["segments"]))
        for chunk in bundle["chunks"]:
            self.assertLessEqual(len(chunk["text"]), extraction.CHUNK_CHARS)

    def test_missing_responses_do_not_imply_complete_extraction(self):
        result = extraction.assemble_responses(self.bundle, {})
        self.assertFalse(result["response_coverage_complete"])
        self.assertEqual(result["records"], [])
        self.assertEqual(result["approved_pce_additions"], 0)

    def test_unreported_mean_or_scan_kind_is_rejected_not_assigned(self):
        payload = self.payload()
        other = dict(payload["claims"][0], measurement_kind="mean_jv")
        payload["claims"].append(other)
        result = extraction.assemble_responses(self.bundle, {self.chunk["chunk_id"]: payload})
        sna = next(row for row in result["records"] if row["Ref_internal_sample_id"] == "SNA")
        self.assertEqual(sna["JV_default_PCE"], 19.55)
        self.assertIn("measurement_kind_not_explicitly_supported", result["observations"][-1]["issues"])
        self.assertEqual(len(result["observations"]), 5)

    def test_categorical_temperature_condition_is_not_a_numeric_temperature(self):
        self.assertNotIn("Stability_temperature_load_condition", extraction.NUMERIC_FIELDS)
        quote = "SNA devices were tested with a constant temperature load condition."
        chunk = {"text": quote, "start": 0, "source_id": "synthetic_condition", "document_id": "synthetic_condition", "chunk_id": "condition"}
        claim = {"sample_label": "SNA", "scope": "sample", "field": "Stability_temperature_load_condition", "value": "constant",
                 "measurement_kind": "stability", "layer_role": "device", "quote": quote}
        _, issues = extraction.validate_claim(claim, chunk, {"SNA"})
        self.assertEqual(issues, [])

    def test_voc_gain_is_not_stored_as_absolute_voc(self):
        quote = "The SNA devices showed a Voc gain of 0.05 V."
        chunk = {"text": quote, "start": 0, "source_id": "synthetic_gain", "document_id": "synthetic_gain", "chunk_id": "gain"}
        claim = {"sample_label": "SNA", "scope": "sample", "field": "JV_default_Voc", "value": 0.05,
                 "measurement_kind": "absolute_voc", "layer_role": "device", "quote": quote}
        _, issues = extraction.validate_claim(claim, chunk, {"SNA"})
        self.assertIn("voc_delta_is_not_an_absolute_voc", issues)

    def test_blank_categories_cannot_fill_schema_fields(self):
        for value in ("", "---", "unknown", "not reported"):
            claim = {"sample_label": "", "scope": "study_shared", "field": "Perovskite_composition_short_form", "value": value,
                     "measurement_kind": "context", "layer_role": "absorber", "quote": self.fixture["composition_quote"]}
            _, issues = extraction.validate_claim(claim, self.chunk, set(self.fixture["expected_source_configurations"]))
            self.assertIn("categorical_value_not_explicitly_present_in_quote", issues)

    def test_etl_annealing_is_not_absorber_annealing(self):
        quote = "The SA SnO2 electron transport layer was annealed at 150 C."
        chunk = {"text": quote, "start": 0, "source_id": "etl", "document_id": "etl", "chunk_id": "etl"}
        claim = {"sample_label": "SA", "scope": "sample", "field": "Perovskite_deposition_thermal_annealing_temperature", "value": 150,
                 "measurement_kind": "context", "layer_role": "absorber", "quote": quote}
        _, issues = extraction.validate_claim(claim, chunk, {"SA"})
        self.assertIn("positive_absorber_processing_binding_missing", issues)

    def test_pce_number_is_not_an_absolute_voc_or_jsc_or_ff(self):
        quote = "The SA device champion PCE was 22.04% (SA)."
        chunk = {"text": quote, "start": 0, "source_id": "target", "document_id": "target", "chunk_id": "target"}
        for field, kind in (("JV_default_Voc", "absolute_voc"), ("JV_default_Jsc", "absolute_jsc"), ("JV_default_FF", "absolute_ff")):
            claim = {"sample_label": "SA", "scope": "sample", "field": field, "value": 22.04,
                     "measurement_kind": kind, "layer_role": "device", "quote": quote}
            _, issues = extraction.validate_claim(claim, chunk, {"SA"})
            self.assertIn("absolute_metric_cue_value_binding_missing", issues)

    def test_shared_subgroup_processing_does_not_broadcast_to_other_samples(self):
        quote = "For all the SA devices, the perovskite film was annealed at 120 C."
        chunk = {"text": quote, "start": 0, "source_id": "group", "document_id": "group", "chunk_id": "group"}
        claim = {"sample_label": "", "scope": "study_shared", "field": "Perovskite_deposition_thermal_annealing_temperature", "value": 120,
                 "measurement_kind": "context", "layer_role": "absorber", "quote": quote}
        _, issues = extraction.validate_claim(claim, chunk, {"SNA", "SA", "ENA", "EA"})
        self.assertIn("subgroup_context_cannot_be_broadcast_to_all_samples", issues)

    def test_champion_target_cannot_invent_forward_or_reverse_scan_assignment(self):
        for field in ("JV_reverse_scan_PCE", "JV_forward_scan_PCE"):
            claim = dict(self.payload()["claims"][0], field=field)
            _, issues = extraction.validate_claim(claim, self.chunk, set(self.fixture["expected_source_configurations"]))
            self.assertIn("scan_specific_field_requires_matching_measurement_kind", issues)
        quote = "SA forward/reverse scans showed a champion PCE of 22.04% (SA)."
        chunk = dict(self.chunk, text=quote, start=0)
        claim = dict(self.payload()["claims"][1], field="JV_reverse_scan_PCE", measurement_kind="reverse_jv", quote=quote)
        _, issues = extraction.validate_claim(claim, chunk, {"SA"})
        self.assertIn("scan_direction_ambiguous_when_both_directions_mentioned", issues)

    def test_native_ollama_request_has_explicit_full_context_and_output_budget(self):
        request = extraction.request_for(self.chunk, self.bundle["publication"])
        self.assertEqual(extraction.API, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request["options"], {"num_ctx": 16384, "num_predict": 4096, "temperature": 0})
        self.assertEqual(request["format"], "json")
        self.assertFalse(request["stream"])
        self.assertNotIn("max_tokens", request)

    def test_length_limited_native_output_is_retained_but_not_parsed_as_complete(self):
        envelope = {"done": True, "done_reason": "length", "message": {"content": '{"samples": []}'}}
        response = mock.Mock(status_code=200)
        response.json.return_value = envelope
        with mock.patch("requests.Session") as session:
            session.return_value.post.return_value = response
            result = extraction.local_response(extraction.request_for(self.chunk, self.bundle["publication"]))
        self.assertEqual(result["response_envelope"], envelope)
        self.assertIn("parse_error", result)
        self.assertNotIn("parsed", result)

    def test_source_hash_mismatch_fails_before_writes_or_inference(self):
        self.source.write_text("changed", encoding="utf-8")
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with mock.patch.object(extraction, "local_response") as infer:
            with self.assertRaises(extraction.SourceError):
                extraction.extract_to_directory(manifest_path, self.root / "output", mode="local")
        infer.assert_not_called()
        self.assertFalse((self.root / "output").exists())

    def test_prepare_only_never_calls_model_and_preserves_sources(self):
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        original = self.source.read_bytes()
        with mock.patch.object(extraction, "local_response") as infer:
            result = extraction.extract_to_directory(manifest_path, self.root / "output", mode="prepare")
        infer.assert_not_called()
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(self.source.read_bytes(), original)
        coverage = json.loads((self.root / "output" / "source_coverage.json").read_text(encoding="utf-8"))
        self.assertFalse(coverage["documents"][1]["analyzed"])
        self.assertTrue((self.root / "output" / "requests" / "chunk_0001.json").is_file())




if __name__ == "__main__":
    unittest.main()
