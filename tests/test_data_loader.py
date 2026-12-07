import pytest

from src.data_loader import DataFileError, locate


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv("SOC_PATH_SHAP_CARDS", raising=False)


def test_finds_file_in_nested_folder(tmp_path):
    target = tmp_path / "nested" / "shap_cards.csv"
    target.parent.mkdir()
    target.write_text("x", encoding="utf-8")
    assert locate("shap_cards", tmp_path) == target


def test_missing_file_names_expected_file(tmp_path):
    with pytest.raises(DataFileError, match="shap_cards.csv"):
        locate("shap_cards", tmp_path)


def test_multiple_matches_are_listed_not_guessed(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "shap_cards.csv").write_text("x", encoding="utf-8")
    with pytest.raises(DataFileError, match="несколько"):
        locate("shap_cards", tmp_path)


def test_explicit_override_wins(tmp_path, monkeypatch):
    target = tmp_path / "renamed.csv"
    target.write_text("x", encoding="utf-8")
    monkeypatch.setenv("SOC_PATH_SHAP_CARDS", str(target))
    assert locate("shap_cards", tmp_path) == target
