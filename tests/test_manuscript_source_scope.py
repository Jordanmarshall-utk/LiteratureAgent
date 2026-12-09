"""Keep local run products out of source validation while retaining science data."""
import importlib.util
from pathlib import Path


def validator():
    path = Path(__file__).resolve().parents[1] / "manuscript/scripts/validate_release.py"
    spec = importlib.util.spec_from_file_location("manuscript_release_validator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_scope_excludes_only_root_runtime_and_private_state(tmp_path):
    included = {
        "README.md", "secrets/README.md",
        "manuscript/analysis/results/scientific.csv",
        "manuscript/analysis/artifacts/scientific.csv",
    }
    excluded = {
        "platform_workspace/run/run_contract.json", "results/run.txt",
        "deliverables/package.txt", "artifacts/run.txt", "lit_outputs/run.txt",
        "secrets/client.json", "secrets/nested/token.json",
    }
    for relative in included | excluded:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example", encoding="utf-8")
    actual = {path.relative_to(tmp_path).as_posix() for path in validator().release_files(tmp_path)}
    assert actual == included


def test_audience_instructions_are_distinct_from_bibliographic_names(tmp_path):
    module = validator()
    path = tmp_path / "example.md"
    for text in ["Prepared for " + "Mah" + "shid", "Instructions for re" + "viewers"]:
        path.write_text(text, encoding="utf-8")
        assert "audience-specific instructions in source text" in module.hygiene_issues(path, tmp_path)
    path.write_text("Ahmadi, " + "Mah" + "shid. Bibliographic author entry.", encoding="utf-8")
    assert not module.hygiene_issues(path, tmp_path)
