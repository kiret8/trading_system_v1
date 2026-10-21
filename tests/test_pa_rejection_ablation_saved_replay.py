from pathlib import Path

import pytest

from scripts.pa_rejection_ablation_saved_replay import prepare_output_dir


def test_prepare_output_dir_creates_a_new_directory_and_parents(tmp_path: Path) -> None:
    out_dir = tmp_path / "runs" / "new-run"

    prepare_output_dir(out_dir)

    assert out_dir.is_dir()


def test_prepare_output_dir_refuses_existing_directory_by_default(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing-run"
    out_dir.mkdir()
    previous_result = out_dir / "scenario_metrics.csv"
    previous_result.write_text("prior results", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--overwrite"):
        prepare_output_dir(out_dir)

    assert previous_result.read_text(encoding="utf-8") == "prior results"


def test_prepare_output_dir_allows_explicit_reuse(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing-run"
    out_dir.mkdir()
    previous_result = out_dir / "scenario_metrics.csv"
    previous_result.write_text("prior results", encoding="utf-8")

    prepare_output_dir(out_dir, overwrite=True)

    assert out_dir.is_dir()
    assert previous_result.read_text(encoding="utf-8") == "prior results"


def test_prepare_output_dir_rejects_a_file_as_output_path(tmp_path: Path) -> None:
    out_path = tmp_path / "not-a-directory"
    out_path.write_text("keep me", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        prepare_output_dir(out_path, overwrite=True)

    assert out_path.read_text(encoding="utf-8") == "keep me"
