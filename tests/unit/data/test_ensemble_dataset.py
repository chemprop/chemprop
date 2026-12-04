import numpy as np
import pytest

from chemprop.data import (
    CuikmolmakerDataset,
    EnsembleDataset,
    MoleculeDatapoint,
    MoleculeDataset,
)

SMIS = ["C", "CC", "CCC", "CCCC", "CO", "CCO", "CCCO", "CN", "CCN", "CCCN", "CCl"]
VAL_INDICES = [[0, 1], [2, 3], [4, 5]]


def make_dataset(Y, smis=SMIS):
    dataset = MoleculeDataset([MoleculeDatapoint.from_smi(s, y) for s, y in zip(smis, Y)])
    dataset.cache = True
    return dataset


@pytest.fixture
def raw():
    Y = np.stack([np.arange(10.0), np.arange(10.0) ** 2], 1)
    Y[7, 1] = np.nan
    return Y


@pytest.fixture
def dataset(raw):
    return make_dataset(raw, SMIS[:10])


@pytest.fixture
def ens(dataset):
    return EnsembleDataset(dataset, VAL_INDICES)


def train_rows(k):
    return [i for i in range(10) if i not in VAL_INDICES[k]]


def test_views_share_the_parent_and_partition_its_rows(ens, dataset):
    assert ens.n_members == 3 and [len(ens.train(k)) for k in range(3)] == [8, 8, 8]
    assert ens.val(1).Y[:, 0].tolist() == [2.0, 3.0]
    assert ens.train(1).Y[:, 0].tolist() == [0.0, 1.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    assert ens.train(1)[2].y.tolist() == [4.0, 16.0] and ens.train(1)[2].mg is dataset[4].mg


def test_normalize_targets_fits_one_scaler_per_member(ens, dataset, raw):
    dataset.normalize_targets()  # a normalization of the parent itself is ignored
    scalers = ens.normalize_targets()
    for k, scaler in enumerate(scalers):
        np.testing.assert_allclose(scaler.mean_, np.nanmean(raw[train_rows(k)], 0))
        np.testing.assert_allclose(ens.val(k).Y, scaler.transform(raw[VAL_INDICES[k]]))
        np.testing.assert_allclose(ens.train(k)[0].y, ens.train(k).Y[0])
    assert np.isnan(ens.train(0).Y[5, 1])  # row 7 is the 6th training row of member 0
    np.testing.assert_array_equal(dataset._Y, raw)


@pytest.mark.parametrize(
    "val_indices, error",
    [
        ([], "at least one member"),
        ([[0], [10]], "out of range"),
        ([[0, 0]], "repeated"),
        ([list(range(10))], "no training"),
    ],
)
def test_invalid_indices(dataset, val_indices, error):
    with pytest.raises(ValueError, match=error):
        EnsembleDataset(dataset, val_indices)


def test_invalid_dataset_class(dataset):
    cuik = CuikmolmakerDataset([MoleculeDatapoint.from_smi("CC", [1.0])])
    with pytest.raises(TypeError):
        EnsembleDataset(cuik, [[0]])
    with pytest.raises(TypeError):
        EnsembleDataset(dataset, VAL_INDICES, unlabeled=cuik)


def test_task_without_labels_in_a_members_training_rows(raw):
    raw[2:, 1] = np.nan  # member 0 validates on the only labeled rows of task 1
    with pytest.raises(ValueError, match="task 1"):
        EnsembleDataset(make_dataset(raw, SMIS[:10]), VAL_INDICES).normalize_targets()
