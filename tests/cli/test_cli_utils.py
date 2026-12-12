import numpy as np
import pytest

import chemprop
from chemprop.cli.common import find_models
from chemprop.cli.main import construct_parser
from chemprop.cli.utils.parsing import get_column_names, parse_indices
from chemprop.cli.utils.utils import _to_str, format_probability_string


def test_parse_indices():
    """
    Testing if CLI parse_indices yields expected results.
    """
    splits = {"train": [0, 1, 2, 4], "val": [3, 5, 6], "test": [7, 8, 9]}
    split_idxs = {"train": "0-2, 4", "val": "3,5-6", "test": [7, 8, 9]}
    split_idxs = {split: parse_indices(idxs) for split, idxs in split_idxs.items()}

    assert split_idxs == splits


def test_find_models(data_dir):
    """
    Testing if CLI find_models gets the correct model paths.
    """
    models = find_models([data_dir / "example_model_v2_regression_mol.pt"])
    assert len(models) == 1
    models = find_models([data_dir / "example_model_v2_regression_mol.ckpt"])
    assert len(models) == 1
    models = find_models([data_dir])
    assert len(models) == 30
    models = find_models(
        [
            data_dir / "example_model_v2_regression_mol.pt",
            data_dir / "example_model_v2_regression_mol.ckpt",
            data_dir,
        ]
    )
    assert len(models) == 32


@pytest.mark.parametrize(
    "path,smiles_cols,rxn_cols,target_cols,ignore_cols,splits_col,weight_col,no_header_row,expected",
    [
        (
            "classification/mol.csv",
            ["smiles"],
            None,
            ["NR-AhR", "NR-ER", "SR-ARE", "SR-MMP"],
            None,
            None,
            None,
            False,
            ["smiles", "NR-AhR", "NR-ER", "SR-ARE", "SR-MMP"],
        ),
        (
            "classification/mol.csv",
            ["smiles"],
            None,
            None,
            None,
            None,
            None,
            False,
            ["smiles", "NR-AhR", "NR-ER", "SR-ARE", "SR-MMP"],
        ),
        (
            "classification/mol.csv",
            None,
            None,
            None,
            ["NR-AhR", "SR-ARE"],
            None,
            None,
            False,
            ["smiles", "NR-ER", "SR-MMP"],
        ),
        ("regression/mol/mol.csv", None, None, None, None, None, None, False, ["smiles", "lipo"]),
        (
            "regression/mol/mol.csv",
            None,
            None,
            ["lipo"],
            None,
            None,
            None,
            False,
            ["smiles", "lipo"],
        ),
        (
            "regression/mol/mol_with_splits.csv",
            ["smiles"],
            None,
            ["lipo"],
            None,
            "split",
            None,
            False,
            ["smiles", "lipo"],
        ),
        (
            "regression/mol/mol_with_splits.csv",
            None,
            None,
            None,
            None,
            "split",
            None,
            False,
            ["smiles", "lipo"],
        ),
        (
            "regression/rxn/rxn.csv",
            None,
            ["smiles"],
            ["ea"],
            None,
            None,
            None,
            False,
            ["smiles", "ea"],
        ),
        (
            "classification/mol+mol.csv",
            ["mol a smiles", "mol b Smiles"],
            None,
            ["synergy"],
            None,
            None,
            None,
            False,
            ["mol a smiles", "mol b Smiles", "synergy"],
        ),
        (
            "classification/mol+mol.csv",
            ["mol a smiles", "mol b Smiles"],
            None,
            None,
            None,
            None,
            None,
            False,
            ["mol a smiles", "mol b Smiles", "synergy"],
        ),
        ("regression/mol/mol.csv", None, None, None, None, None, None, True, ["SMILES", "pred_0"]),
    ],
)
def test_get_column_names(
    data_dir,
    path,
    smiles_cols,
    rxn_cols,
    target_cols,
    ignore_cols,
    splits_col,
    weight_col,
    no_header_row,
    expected,
):
    """
    Testing if CLI get_column_names gets the correct column names.
    """
    input_cols, target_cols = get_column_names(
        data_dir / path,
        smiles_cols,
        rxn_cols,
        target_cols,
        ignore_cols,
        splits_col,
        weight_col,
        no_header_row,
    )

    assert input_cols + target_cols == expected


@pytest.mark.parametrize(
    "descriptor_cols,expected_targets",
    [(None, ["y", "temperature", "pressure"]), (["temperature"], ["y", "pressure"])],
)
def test_get_column_names_excludes_descriptor_columns(data_dir, descriptor_cols, expected_targets):
    """
    Testing that inferred target columns leave out the extra descriptor columns.
    """
    input_cols, target_cols = get_column_names(
        data_dir / "regression/mol/mol_with_descriptors.csv",
        None,
        None,
        None,
        None,
        "split",
        None,
        descriptor_cols=descriptor_cols,
    )

    assert input_cols == ["smiles"]
    assert target_cols == expected_targets


@pytest.mark.parametrize("string,expected_output", [(1, "1.000000e+00"), (1e-77, "1.000000e-77")])
def test__to_str(string: float, expected_output: str):
    """
    Testing numeric conversion to scientific notation string format.
    """
    assert _to_str(string) == expected_output


@pytest.mark.parametrize(
    "test_predictions,expected_output",
    [
        (
            np.array(
                [[[3.3954e-01, 6.3595e-01, 2.4509e-02]], [[9.8928e-01, 1.0667e-02, 4.8996e-05]]]
            ),
            np.array(
                [
                    ["3.395400e-01,6.359500e-01,2.450900e-02"],
                    ["9.892800e-01,1.066700e-02,4.899600e-05"],
                ]
            ),
        )
    ],
)
def test_format_probability_string(test_predictions: np.ndarray, expected_output: np.ndarray):
    """
    Testing conversion of prediction arrays to comma-separated string format.
    """
    np.testing.assert_array_equal(format_probability_string(test_predictions), expected_output)


@pytest.mark.parametrize(
    "input_shape,expected_output_shape",
    [((4, 2, 3), (4, 2)), ((2, 499, 1, 3), (2, 499, 1)), ((51, 1, 3), (51, 1))],
)
def test_format_probability_string__various_dimensions(
    input_shape: int, expected_output_shape: int
):
    """
    Testing dimensional consistency across arrays of varying shapes.
    """
    expected_output = np.full(expected_output_shape, "1.000000e+00,1.000000e+00,1.000000e+00")
    np.testing.assert_array_equal(format_probability_string(np.ones(input_shape)), expected_output)


def test_version_flag(capsys):
    """
    Testing that --version prints version and exits with code 0.
    """
    parser = construct_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"chemprop {chemprop.__version__}" in captured.out


def test_help_shows_version(monkeypatch):
    """
    Testing that -h output includes the version string.
    """
    parser = construct_parser()
    help_text = parser.format_help()
    assert chemprop.__version__ in help_text
