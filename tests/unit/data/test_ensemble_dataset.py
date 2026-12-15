import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
import torch

from chemprop.data import CuikmolmakerDataset, EnsembleDataset, MoleculeDatapoint, MoleculeDataset

SMIS = ["C", "CC", "CCC", "CCCC", "CO", "CCO", "CCCO", "CN", "CCN", "CCCN", "CCl"]
VAL_INDICES = [[0, 1], [2, 3], [4, 5]]


def make_dataset(Y=None, smis=SMIS):
    Y = [None] * len(smis) if Y is None else Y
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


def test_normalize_targets_fits_one_scaler_per_member(ens, dataset, raw):
    dataset.normalize_targets()  # a normalization of the parent itself is ignored
    scalers = ens.normalize_targets()
    for k, scaler in enumerate(scalers):
        np.testing.assert_allclose(scaler.mean_, np.nanmean(raw[train_rows(k)], 0))
        np.testing.assert_allclose(ens.val_view(k).Y, scaler.transform(raw[VAL_INDICES[k]]))
        np.testing.assert_allclose(ens.train_view(k)[0].y, ens.train_view(k).Y[0])
    assert np.isnan(ens.train_view(0).Y[5, 1])  # row 7 is the 6th training row of member 0
    np.testing.assert_array_equal(dataset._Y, raw)


def test_normalize_targets_uses_the_given_scalers(ens, raw):
    given = [StandardScaler().fit(raw + k) for k in range(3)]
    assert ens.normalize_targets(given) == given
    for k, scaler in enumerate(given):
        np.testing.assert_allclose(ens.val_view(k).Y, scaler.transform(raw[VAL_INDICES[k]]))
    with pytest.raises(ValueError, match="one scaler per member"):
        ens.normalize_targets(given[:2])


@pytest.mark.parametrize(
    "val_indices, error",
    [
        ([], "at least one member"),
        ([[0], [10]], "out of range"),
        ([[0, 0]], "repeated"),
        ([list(range(10))], "no training"),
        ([[0, 1], []], "no validation"),
    ],
)
def test_invalid_input(dataset, val_indices, error):
    with pytest.raises(ValueError, match=error):
        EnsembleDataset(dataset, val_indices)
    cuik = CuikmolmakerDataset([MoleculeDatapoint.from_smi("CC", [1.0])])
    with pytest.raises(TypeError):
        EnsembleDataset(dataset, VAL_INDICES, unlabeled=cuik)


def test_task_without_labels_in_a_members_training_rows(raw):
    raw[2:, 1] = np.nan  # member 0 validates on the only labeled rows of task 1
    with pytest.raises(ValueError, match="task 1"):
        EnsembleDataset(make_dataset(raw, SMIS[:10]), VAL_INDICES).normalize_targets()


def targets_of(batch):
    return batch.Y[:, 0].tolist()


def test_each_member_gets_shuffled_batches_of_its_own_rows():
    torch.manual_seed(0)
    ens = EnsembleDataset(make_dataset(np.arange(11.0)[:, None]), VAL_INDICES)
    steps = [batch for batch, _, _ in ens.train_dataloader(batch_size=4)]
    assert len(steps) == 2 and all(len(step) == 3 for step in steps)  # the batch of one is dropped
    assert all(len(b.bmg) == 4 for step in steps for b in step)
    for k in range(3):
        seen = sum((targets_of(step[k]) for step in steps), [])
        assert len(set(seen)) == 8 and set(seen) <= set(ens.train_view(k).Y[:, 0])
        assert seen != sorted(seen)


def test_class_balance_gives_each_member_as_many_actives_as_inactives():
    Y = np.zeros((11, 1))
    Y[[0, 2, 4, 6]] = 1.0
    ens = EnsembleDataset(make_dataset(Y), VAL_INDICES)
    steps = [batch for batch, _, _ in ens.train_dataloader(batch_size=2, class_balance=True)]
    assert len(steps) == 3  # each member trains on 3 actives and 6 inactives
    assert all(sorted(targets_of(b)) == [0.0, 1.0] for step in steps for b in step)


def test_unlabeled_loader_is_cycled_across_epochs():
    labeled = make_dataset(np.arange(11.0)[:, None])
    # 9 training rows per member: 3 steps per epoch of 3 rows; 6 unlabeled rows in batches of 4
    loader = EnsembleDataset(labeled, VAL_INDICES, make_dataset(smis=SMIS[:6])).train_dataloader(
        3, 4
    )
    sizes = [len(batch[3][0]) for _ in range(2) for batch, _, _ in loader]
    assert sizes == [4, 2, 4, 2, 4, 2]
    # more unlabeled batches than steps: the epoch keeps its 3 steps
    loader = EnsembleDataset(labeled, VAL_INDICES, make_dataset(smis=SMIS[:6])).train_dataloader(
        3, 1
    )
    assert len(list(loader)) == 3
    # a final unlabeled batch of one is dropped (batch normalization needs two)
    loader = EnsembleDataset(labeled, VAL_INDICES, make_dataset(smis=SMIS[:5])).train_dataloader(
        3, 4
    )
    assert [len(batch[3][0]) for batch, _, _ in loader] == [4, 4, 4]
    # unless it is the only batch
    loader = EnsembleDataset(labeled, VAL_INDICES, make_dataset(smis=SMIS[:1])).train_dataloader(
        3, 4
    )
    assert [len(batch[3][0]) for batch, _, _ in loader] == [1, 1, 1]


def test_seeded_training_batches_are_reproducible():
    ens = EnsembleDataset(
        make_dataset(np.arange(11.0)[:, None]), VAL_INDICES, make_dataset(smis=SMIS[:6])
    )

    def epoch(seed):
        return [
            [targets_of(b) for b in batch[:3]] for batch, _, _ in ens.train_dataloader(3, seed=seed)
        ]

    assert epoch(1) == epoch(1) != epoch(2)
    # each member has its own order: the positions in their views of the first batch differ
    positions = [
        [list(ens.train_view(k).Y[:, 0]).index(t) for t in targets]
        for k, targets in enumerate(epoch(1)[0])
    ]
    assert positions != [positions[0]] * 3


def test_val_dataloaders_keep_the_given_order(caplog):
    val_indices = [[5, 0, 3, 1, 4], [6, 9], [7, 8]]
    ens = EnsembleDataset(make_dataset(np.arange(11.0)[:, None]), val_indices)
    loaders = ens.val_dataloaders(batch_size=1)
    assert len(loaders) == 3
    for k, loader in enumerate(loaders):
        assert sum((targets_of(b) for b in loader), []) == val_indices[k]
    first = list(ens.val_dataloaders(batch_size=4)[0])
    expected = [5.0, 0.0, 3.0, 1.0]  # the batch of one is dropped
    assert sum((targets_of(b) for b in first), []) == expected
    assert "Dropping last batch of size 1" in caplog.text
    with pytest.raises(ValueError, match="member 1"):  # left without validation data
        EnsembleDataset(ens.dataset, [[0, 1], [2]]).val_dataloaders()
