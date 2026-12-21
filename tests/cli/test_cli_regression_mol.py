"""This tests the CLI functionality of training and predicting a regression model on a single molecule.
"""

import json
import pickle
import sys

import pytest
import torch

from chemprop.cli.hpopt import NO_HYPEROPT, NO_OPTUNA, NO_RAY
from chemprop.cli.main import main
from chemprop.cli.train import FoundationModels, TrainSubcommand
from chemprop.models.model import MPNN

pytestmark = pytest.mark.CLI


@pytest.fixture
def data_path(data_dir):
    return (
        str(data_dir / "regression" / "mol" / "mol.csv"),
        str(data_dir / "regression" / "mol" / "descriptors.npz"),
        str(data_dir / "regression" / "mol" / "atom_features.npz"),
        str(data_dir / "regression" / "mol" / "bond_features.npz"),
        str(data_dir / "regression" / "mol" / "atom_descriptors.npz"),
    )


@pytest.fixture
def bounded_data_path(data_dir):
    return str(data_dir / "regression" / "bounded.csv")


@pytest.fixture
def model_path(data_dir):
    return str(data_dir / "example_model_v2_regression_mol.pt")


@pytest.fixture
def extra_model_path(data_dir):
    return str(data_dir / "example_model_v2_regression_mol_with_metrics.ckpt")


@pytest.fixture
def mve_model_path(data_dir):
    return str(data_dir / "example_model_v2_regression_mve_mol.pt")


@pytest.fixture
def evidential_model_path(data_dir):
    return str(data_dir / "example_model_v2_regression_evidential_mol.pt")


@pytest.fixture
def quantile_model_path(data_dir):
    return str(data_dir / "example_model_v2_regression_quantile_mol.pt")


@pytest.fixture
def config_path(data_dir):
    return str(data_dir / "regression" / "mol" / "config.toml")


@pytest.fixture
def data_with_descriptors_path(data_dir):
    return str(data_dir / "regression" / "mol" / "mol_with_descriptors.csv")


def test_train_quick(monkeypatch, data_path):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--show-individual-scores",
        "--ffn-hidden-dim",
        "300",
        "600",
        "--ffn-num-layers",
        "2",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_train_quick_from_foundation(monkeypatch, data_path):
    input_path, *_ = data_path

    for foundation in FoundationModels.keys():
        args = [
            "chemprop",
            "train",
            "-i",
            input_path,
            "--epochs",
            "1",
            "--warmup-epochs",
            "0",
            "--num-workers",
            "0",
            "--show-individual-scores",
            "--from-foundation",
            foundation,
        ]

        with monkeypatch.context() as m:
            m.setattr("sys.argv", args)
            main()


def test_train_quick_from_local_foundation(monkeypatch, data_path, model_path):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--show-individual-scores",
        "--from-foundation",
        model_path,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_train_config(monkeypatch, config_path, tmp_path):
    args = [
        "chemprop",
        "train",
        "--config-path",
        config_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    new_config_path = tmp_path / "config.toml"
    parser = TrainSubcommand.parser

    new_args = parser.parse_args(["--config-path", str(new_config_path)])
    old_args = parser.parse_args(["--config-path", str(config_path)])

    for key, value in old_args.__dict__.items():
        if key not in ["config_path", "output_dir", "epochs"]:
            assert getattr(new_args, key) == value

    assert new_args.epochs == 3


def test_train_quick_features(monkeypatch, data_path):
    (
        input_path,
        descriptors_path,
        atom_features_path,
        bond_features_path,
        atom_descriptors_path,
    ) = data_path

    base_args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--descriptors-path",
        descriptors_path,
        "--atom-features-path",
        atom_features_path,
        "--bond-features-path",
        bond_features_path,
        "--atom-descriptors-path",
        atom_descriptors_path,
    ]

    task_types = ["", "regression-mve", "regression-evidential", "regression-quantile"]

    for task_type in task_types:
        args = base_args.copy()

        if task_type:
            args += ["--task-type", task_type]

        if task_type == "regression-evidential":
            args += ["--evidential-regularization", "0.2"]

        with monkeypatch.context() as m:
            m.setattr("sys.argv", args)
            main()


def test_train_quick_features_cuikmolmaker(monkeypatch, data_path):
    (
        input_path,
        descriptors_path,
        atom_features_path,
        bond_features_path,
        atom_descriptors_path,
    ) = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--descriptors-path",
        descriptors_path,
        "--atom-features-path",
        atom_features_path,
        "--bond-features-path",
        bond_features_path,
        "--atom-descriptors-path",
        atom_descriptors_path,
        "--use-cuikmolmaker-featurization",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_quick(monkeypatch, data_path, model_path):
    input_path, *_ = data_path
    args = ["chemprop", "predict", "-i", input_path, "--model-path", model_path]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_quick_cuikmolmaker(monkeypatch, data_path, model_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        model_path,
        "--use-cuikmolmaker-featurization",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_ensemble_quick(monkeypatch, data_path, model_path, extra_model_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        model_path,
        extra_model_path,
        "--uncertainty-method",
        "ensemble",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_dropout_quick(monkeypatch, data_path, model_path, extra_model_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        model_path,
        extra_model_path,
        "--uncertainty-method",
        "dropout",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_mve_quick(monkeypatch, data_path, mve_model_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        mve_model_path,
        "--cal-path",
        input_path,
        "--uncertainty-method",
        "mve",
        "--calibration-method",
        "zscaling",
        "--evaluation-methods",
        "nll-regression",
        "miscalibration_area",
        "ence",
        "spearman",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_evidential_quick(monkeypatch, data_path, evidential_model_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        evidential_model_path,
        "--cal-path",
        input_path,
        "--uncertainty-method",
        "evidential-total",
        "--calibration-method",
        "zscaling",
        "--evaluation-methods",
        "nll-regression",
        "miscalibration_area",
        "ence",
        "spearman",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_quantile_quick(monkeypatch, data_path, quantile_model_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        quantile_model_path,
        "--cal-path",
        input_path,
        "--uncertainty-method",
        "quantile-regression",
        "--calibration-method",
        "conformal-regression",
        "--conformal-alpha",
        "0.1",
        "--evaluation-methods",
        "spearman",
        "conformal-coverage-regression",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


@pytest.mark.parametrize("ffn_block_index", ["0", "1"])
def test_fingerprint_quick(monkeypatch, data_path, model_path, ffn_block_index):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "fingerprint",
        "-i",
        input_path,
        "--model-path",
        model_path,
        "--ffn-block-index",
        ffn_block_index,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_train_output_structure(monkeypatch, data_path, tmp_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
        "--save-smiles-splits",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "model_0" / "best.pt").exists()
    assert (tmp_path / "model_0" / "checkpoints" / "last.ckpt").exists()
    assert (tmp_path / "model_0" / "trainer_logs" / "version_0").exists()
    assert (tmp_path / "train_smiles.csv").exists()
    assert (tmp_path / "model_0" / "test_predictions.csv").exists()


def test_train_output_structure_replicate_ensemble(monkeypatch, data_path, tmp_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
        "--save-smiles-splits",
        "--split-type",
        "random",
        "--num-replicates",
        "3",
        "--ensemble-size",
        "2",
        "--metrics",
        "mse",
        "rmse",
        "--molecule-featurizers",
        "rdkit_2d",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "replicate_2" / "model_1" / "best.pt").exists()
    assert (tmp_path / "replicate_2" / "model_1" / "checkpoints" / "last.ckpt").exists()
    assert (tmp_path / "replicate_2" / "model_1" / "trainer_logs" / "version_0").exists()
    assert (tmp_path / "replicate_2" / "train_smiles.csv").exists()


def test_train_csv_splits(monkeypatch, data_dir, tmp_path):
    input_path = str(data_dir / "regression" / "mol" / "mol_with_splits.csv")
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--smiles-columns",
        "smiles",
        "--target-columns",
        "lipo",
        "--splits-column",
        "split",
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_train_splits_file(monkeypatch, data_path, tmp_path):
    input_path, *_ = data_path
    splits_file = str(tmp_path / "splits.json")
    splits = [
        {"train": [0, 1], "val": "2-3", "test": "4,5"},
        {"val": [0, 1], "test": "2-3", "train": "4,5"},
    ]

    with open(splits_file, "w") as f:
        json.dump(splits, f)

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
        "--splits-file",
        splits_file,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_predict_output_structure(monkeypatch, data_path, model_path, tmp_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        model_path,
        model_path,
        "--output",
        str(tmp_path / "preds.csv"),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "preds.csv").exists()
    assert (tmp_path / "preds_individual.csv").exists()


@pytest.mark.parametrize("ffn_block_index", ["0", "1"])
def test_fingerprint_output_structure(
    monkeypatch, data_path, model_path, tmp_path, ffn_block_index
):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "fingerprint",
        "-i",
        input_path,
        "--model-path",
        model_path,
        "--output",
        str(tmp_path / "fps.csv"),
        "--ffn-block-index",
        ffn_block_index,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "fps_0.csv").exists()


def test_train_outputs(monkeypatch, data_path, tmp_path):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    checkpoint_path = tmp_path / "model_0" / "checkpoints" / "last.ckpt"

    model = MPNN.load_from_checkpoint(checkpoint_path)
    assert model is not None


@pytest.mark.parametrize(
    "extra_args,expected",
    [
        (
            ["--task-type", "regression-evidential", "--v-kl", "0.5", "--eps", "1e-4"],
            {"v_kl": 0.5, "eps": 1e-4},
        ),
        (
            [
                "--task-type",
                "regression-evidential",
                "--v-kl",
                "0.5",
                "--eps",
                "1e-4",
                "--loss-function",
                "evidential",
            ],
            {"v_kl": 0.5, "eps": 1e-4},
        ),
        (["--task-type", "regression-quantile", "--alpha", "0.05"], {"alpha": 0.05}),
        (["--task-type", "regression-evidential"], {"v_kl": 0.2, "eps": 1e-8}),
        (
            ["--task-type", "regression-evidential", "--loss-function", "evidential"],
            {"v_kl": 0.0, "eps": 1e-8},
        ),
        (["--task-type", "regression-quantile"], {"alpha": 0.1}),
    ],
)
def test_train_loss_hyperparameters(monkeypatch, data_path, tmp_path, extra_args, expected):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
        *extra_args,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    model = MPNN.load_from_checkpoint(tmp_path / "model_0" / "checkpoints" / "last.ckpt")

    for key, value in expected.items():
        assert getattr(model.predictor.criterion, key) == pytest.approx(value)


@pytest.mark.parametrize(
    "extra_args,expected",
    [
        (["--v-kl", "0.5"], {"v_kl": 0.5, "eps": 1e-8}),
        ([], {"v_kl": 0.2, "eps": 1e-8}),
        (["--loss-function", "evidential"], {"v_kl": 0.0, "eps": 1e-8}),
    ],
)
def test_train_config_replays_loss_hyperparameters(
    monkeypatch, data_path, tmp_path, extra_args, expected
):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--task-type",
        "regression-evidential",
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path / "original"),
        *extra_args,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    args = [
        "chemprop",
        "train",
        "--config-path",
        str(tmp_path / "original" / "config.toml"),
        "--save-dir",
        str(tmp_path / "replay"),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    for run in ["original", "replay"]:
        model = MPNN.load_from_checkpoint(tmp_path / run / "model_0" / "checkpoints" / "last.ckpt")
        for key, value in expected.items():
            assert getattr(model.predictor.criterion, key) == pytest.approx(value)


@pytest.mark.parametrize("legacy", [True, False])
def test_train_legacy_config_warns(monkeypatch, capsys, data_path, tmp_path, legacy):
    input_path, *_ = data_path

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"data-path = [{input_path}]\n"
        "task-type = regression-evidential\n"
        "epochs = 3\n"
        "num-workers = 0\n" + ("v-kl = 0.0\neps = 1e-08\nalpha = 0.1\n" if legacy else "")
    )
    args = [
        "chemprop",
        "train",
        "--config-path",
        str(config_path),
        "--save-dir",
        str(tmp_path / "replay"),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert ("Chemprop v2.3.1 and earlier" in capsys.readouterr().err) == legacy
    model = MPNN.load_from_checkpoint(tmp_path / "replay" / "model_0" / "checkpoints" / "last.ckpt")
    assert model.predictor.criterion.v_kl == pytest.approx(0.0 if legacy else 0.2)


def test_freeze_model(monkeypatch, data_path, model_path, tmp_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
        "--checkpoint",
        model_path,
        "--freeze-encoder",
        "--frzn-ffn-layers",
        "1",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    checkpoint_path = tmp_path / "model_0" / "checkpoints" / "last.ckpt"

    trained_model = MPNN.load_from_checkpoint(checkpoint_path)
    frzn_model = MPNN.load_from_file(model_path)

    assert torch.equal(
        trained_model.message_passing.W_o.weight, frzn_model.message_passing.W_o.weight
    )
    assert torch.equal(
        trained_model.predictor.ffn[0][0].weight, frzn_model.predictor.ffn[0][0].weight
    )


def test_checkpoint_model(monkeypatch, data_path, model_path, tmp_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
        "--checkpoint",
        model_path,
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    checkpoint_path = tmp_path / "model_0" / "checkpoints" / "last.ckpt"

    model = MPNN.load_from_checkpoint(checkpoint_path)
    assert model is not None


def test_train_then_predict_weights_only(monkeypatch, data_path, tmp_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--save-dir",
        str(tmp_path),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    model_path = str(tmp_path / "model_0" / "best.pt")
    MPNN.load_from_checkpoint(tmp_path / "model_0" / "checkpoints" / "last.ckpt", weights_only=True)

    for subcommand, extra_args in [("predict", []), ("fingerprint", ["--ffn-block-index", "0"])]:
        args = [
            "chemprop",
            subcommand,
            *extra_args,
            "-i",
            input_path,
            "--model-path",
            model_path,
            "--weights-only",
            "true",
            "--output",
            str(tmp_path / f"{subcommand}.csv"),
        ]
        with monkeypatch.context() as m:
            m.setattr("sys.argv", args)
            main()


@pytest.mark.unsafe_load
def test_predict_old_model_weights_only(monkeypatch, data_path, pre_v2_4_model_path, tmp_path):
    input_path, *_ = data_path
    model_path = str(pre_v2_4_model_path("pre_v2_4_model_files/example_model_v2_regression_mol.pt"))
    args = [
        "chemprop",
        "predict",
        "-i",
        input_path,
        "--model-path",
        model_path,
        "--output",
        str(tmp_path / "preds.csv"),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args + ["--weights-only", "false"])
        main()

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args + ["--weights-only", "true"])
        with pytest.raises(pickle.UnpicklingError, match="chemprop convert"):
            main()


@pytest.mark.skipif(NO_RAY or NO_OPTUNA, reason="Optuna not installed")
@pytest.mark.skipif(
    sys.platform == "win32" or (sys.platform == "darwin" and sys.version_info[:2] == (3, 11)),
    reason="hpopt is slow, run only on some systems",
)
def test_optuna_quick(monkeypatch, data_path, tmp_path):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "hpopt",
        "-i",
        input_path,
        "--epochs",
        "6",
        "--hpopt-save-dir",
        str(tmp_path),
        "--raytune-num-samples",
        "2",
        "--raytune-search-algorithm",
        "optuna",
        "--molecule-featurizers",
        "morgan_count",
        "--search-parameter-keywords",
        "all",
        "--depth",
        "1",
        "--message-hidden-dim",
        "8",
        "--ffn-num-layers",
        "1",
        "--ffn-hidden-dim",
        "8",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "best_config.toml").exists()
    assert (tmp_path / "best_checkpoint.ckpt").exists()
    assert (tmp_path / "all_progress.csv").exists()
    assert (tmp_path / "ray_results").exists()

    args = [
        "chemprop",
        "train",
        "--config-path",
        str(tmp_path / "best_config.toml"),
        "--save-dir",
        str(tmp_path),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "model_0" / "best.pt").exists()


@pytest.mark.skipif(NO_RAY or NO_HYPEROPT, reason="Ray and/or Hyperopt not installed")
@pytest.mark.skipif(
    sys.platform == "win32" or (sys.platform == "darwin" and sys.version_info[:2] == (3, 12)),
    reason="hpopt is slow, run only on some systems",
)
def test_hyperopt_quick(monkeypatch, data_path, tmp_path):
    (
        input_path,
        descriptors_path,
        atom_features_path,
        bond_features_path,
        atom_descriptors_path,
    ) = data_path

    args = [
        "chemprop",
        "hpopt",
        "-i",
        input_path,
        "--epochs",
        "6",
        "--hpopt-save-dir",
        str(tmp_path),
        "--raytune-num-samples",
        "2",
        "--raytune-search-algorithm",
        "hyperopt",
        "--molecule-featurizers",
        "morgan_binary",
        "--search-parameter-keywords",
        "all",
        "--descriptors-path",
        descriptors_path,
        "--atom-features-path",
        atom_features_path,
        "--bond-features-path",
        bond_features_path,
        "--atom-descriptors-path",
        atom_descriptors_path,
        "--depth",
        "1",
        "--message-hidden-dim",
        "8",
        "--ffn-num-layers",
        "1",
        "--ffn-hidden-dim",
        "8",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "best_config.toml").exists()
    assert (tmp_path / "best_checkpoint.ckpt").exists()
    assert (tmp_path / "all_progress.csv").exists()
    assert (tmp_path / "ray_results").exists()

    args = [
        "chemprop",
        "train",
        "--config-path",
        str(tmp_path / "best_config.toml"),
        "--save-dir",
        str(tmp_path),
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "model_0" / "best.pt").exists()


def test_custom_activation_quick(monkeypatch, data_path):
    input_path, *_ = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--activation",
        "SOFTPLUS",
        "--activation-args",
        "1.0",
        "threshold=15",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_empty_testset(monkeypatch, data_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--smiles-columns",
        "smiles",
        "--target-columns",
        "lipo",
        "--split-sizes",
        "0.5",
        "0.5",
        "0",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_empty_valset(monkeypatch, data_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--smiles-columns",
        "smiles",
        "--target-columns",
        "lipo",
        "--split-sizes",
        "0.5",
        "0",
        "0.5",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_only_trainset(monkeypatch, data_path):
    input_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--epochs",
        "3",
        "--smiles-columns",
        "smiles",
        "--target-columns",
        "lipo",
        "--split-sizes",
        "1",
        "0",
        "0",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_save_data_splits(monkeypatch, data_path, tmp_path):
    (
        input_path,
        descriptors_path,
        atom_features_path,
        bond_features_path,
        atom_descriptors_path,
    ) = data_path

    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--save-data-splits",
        "--output-dir",
        str(tmp_path),
        "--descriptors-path",
        descriptors_path,
        "--atom-features-path",
        atom_features_path,
        "--bond-features-path",
        bond_features_path,
        "--atom-descriptors-path",
        atom_descriptors_path,
        "--epochs",
        "3",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    assert (tmp_path / "splits.json").exists()
    assert (tmp_path / "train_atom_desc_0.npz").exists()
    assert (tmp_path / "val_atom_desc_0.npz").exists()
    assert (tmp_path / "test_atom_desc_0.npz").exists()
    assert (tmp_path / "train_atom_feat_0.npz").exists()
    assert (tmp_path / "val_atom_feat_0.npz").exists()
    assert (tmp_path / "test_atom_feat_0.npz").exists()


def test_descriptors_column(monkeypatch, data_with_descriptors_path):
    args = [
        "chemprop",
        "train",
        "-i",
        data_with_descriptors_path,
        "--target-columns",
        "y",
        "--descriptors-columns",
        "temperature",
        "--splits-column",
        "split",
        "--epochs",
        "3",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_descriptors_columns(monkeypatch, data_with_descriptors_path):
    args = [
        "chemprop",
        "train",
        "-i",
        data_with_descriptors_path,
        "--target-columns",
        "y",
        "--descriptors-columns",
        "temperature",
        "pressure",
        "--splits-column",
        "split",
        "--epochs",
        "3",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_descriptors_multisource(monkeypatch, data_path):
    input_path, descriptors_path, *_ = data_path
    args = [
        "chemprop",
        "train",
        "-i",
        input_path,
        "--target-columns",
        "lipo",
        "--descriptors-columns",
        "lipo",
        "--descriptors-path",
        descriptors_path,
        "--epochs",
        "3",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_multiple_data_files(monkeypatch, data_path):
    input_path, *_ = data_path

    args = ["chemprop", "train", "-i", input_path, input_path, input_path]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()

    args = ["chemprop", "train", "-i", input_path, input_path, "--split-sizes", "0.9", "0.1", "0.0"]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()


def test_bounded(monkeypatch, bounded_data_path):
    args = [
        "chemprop",
        "train",
        "-i",
        bounded_data_path,
        "--target-columns",
        "logSolubility",
        "--epochs",
        "3",
        "-l",
        "bounded-mse",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()
