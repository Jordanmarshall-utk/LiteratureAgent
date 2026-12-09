from pathlib import Path

import pytest

from scripts.requirements_fingerprint import fingerprint


def test_changing_included_dependency_invalidates_installed_fingerprint(tmp_path):
    platform = tmp_path / "requirements-platform.txt"
    platform.write_text("-r requirements.txt\nstreamlit>=1.40,<2\n", encoding="utf-8")
    core = tmp_path / "requirements.txt"
    core.write_text("pandas\n", encoding="utf-8")
    installed = fingerprint(platform)
    core.write_text("pandas\njsonschema>=4.18\n", encoding="utf-8")
    assert fingerprint(platform) != installed
    # The parent file did not change: its old standalone hash would miss this upgrade.
    assert platform.read_text(encoding="utf-8") == "-r requirements.txt\nstreamlit>=1.40,<2\n"


def test_nested_constraints_are_included_and_unrelated_files_are_ignored(tmp_path):
    platform = tmp_path / "requirements-platform.txt"
    platform.write_text("--requirement=core.txt\n", encoding="utf-8")
    (tmp_path / "core.txt").write_text("-c constraints.txt\npandas\n", encoding="utf-8")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("pandas<3\n", encoding="utf-8")
    before = fingerprint(platform)
    (tmp_path / "unrelated.txt").write_text("unrelated change", encoding="utf-8")
    assert fingerprint(platform) == before
    constraints.write_text("pandas<4\n", encoding="utf-8")
    assert fingerprint(platform) != before


def test_requirements_include_cycle_fails_clearly(tmp_path):
    root = tmp_path / "requirements.txt"
    root.write_text("-r requirements.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="include cycle"):
        fingerprint(root)
