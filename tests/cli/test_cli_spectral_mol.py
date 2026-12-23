"""This tests the CLI functionality of training a spectral model on a single molecule.
"""

import pytest

from chemprop.cli.main import main

pytestmark = pytest.mark.CLI


def test_train_quick(monkeypatch, data_dir):
    args = [
        "chemprop",
        "train",
        "-i",
        str(data_dir / "spectra.csv"),
        "--task-type",
        "spectral",
        "--epochs",
        "3",
        "--num-workers",
        "0",
        "--metrics",
        "sid",
        "jsd",
        "wasserstein",
        "rmse",
        "--show-individual-scores",
    ]

    with monkeypatch.context() as m:
        m.setattr("sys.argv", args)
        main()
