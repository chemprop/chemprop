import logging
from typing import Iterator, Sequence

from lightning.pytorch.utilities.combined_loader import CombinedLoader
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from chemprop.data.collate import collate_batch
from chemprop.data.datasets import Datum, MoleculeDataset, ReactionDataset

logger = logging.getLogger(__name__)

_SUPPORTED_DATASETS = (MoleculeDataset, ReactionDataset)


class _MemberView(Dataset):
    """The rows ``indices`` of ``dataset``, with the targets ``Y``"""

    def __init__(
        self, dataset: MoleculeDataset | ReactionDataset, indices: np.ndarray, Y: np.ndarray
    ):
        self.dataset = dataset
        self.indices = indices
        self.Y = Y

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Datum:
        return self.dataset[self.indices[idx]]._replace(y=self.Y[idx])


class EnsembleDataset:
    r"""The data of an ensemble whose members are trained together, each with its own validation
    data.

    Member ``k`` validates on the rows ``val_indices[k]`` of ``dataset`` and trains on all other
    rows. The members' training and validation data are views of ``dataset``, so each datum is
    featurized once, however many members use it. Set ``dataset.cache = True`` to featurize the
    data in advance.

    Parameters
    ----------
    dataset : MoleculeDataset | ReactionDataset
        the labeled data. Any test data must have been removed from it.
    val_indices : Sequence[Sequence[int]]
        the indices of the rows that each member validates on. Give every member the same indices
        for a validation set shared by all members.
    unlabeled : MoleculeDataset | ReactionDataset | None, default=None
        data without targets, on which the members are trained to agree with each other (see
        :class:`~chemprop.models.EnsembleMPNN`)

    Raises
    ------
    TypeError
        if ``dataset`` or ``unlabeled`` is not a :class:`MoleculeDataset` or a
        :class:`ReactionDataset`
    ValueError
        if there are no members, if an index is out of range or repeated within a member, or if a
        member has no training data
    """

    def __init__(
        self,
        dataset: MoleculeDataset | ReactionDataset,
        val_indices: Sequence[Sequence[int]],
        unlabeled: MoleculeDataset | ReactionDataset | None = None,
    ):
        for d in (dataset, unlabeled):
            if d is not None and type(d) not in _SUPPORTED_DATASETS:
                raise TypeError(
                    f"Unsupported dataset! got: {type(d).__name__}. "
                    f"expected one of: {[cls.__name__ for cls in _SUPPORTED_DATASETS]}"
                )
        if len(val_indices) == 0:
            raise ValueError("There must be at least one member!")

        self.dataset = dataset
        self.unlabeled = unlabeled
        self._val_idxs, self._train_idxs = [], []
        for k, indices in enumerate(val_indices):
            val_idxs = np.asarray(indices, dtype=int).reshape(-1)
            if ((val_idxs < 0) | (val_idxs >= len(dataset))).any():
                raise ValueError(f"The validation indices of member {k} are out of range!")
            if len(np.unique(val_idxs)) < len(val_idxs):
                raise ValueError(f"The validation indices of member {k} are repeated!")
            train_idxs = np.setdiff1d(np.arange(len(dataset)), val_idxs)
            if len(train_idxs) == 0:
                raise ValueError(f"Member {k} has no training data!")
            if len(val_idxs) == 0:
                raise ValueError(f"Member {k} has no validation data!")
            self._val_idxs.append(val_idxs)
            self._train_idxs.append(train_idxs)

        self._scalers = None

    @property
    def n_members(self) -> int:
        """the number of members of the ensemble"""
        return len(self._val_idxs)

    def train(self, k: int) -> Dataset:
        """the training data of member ``k``"""
        return self._view(self._train_idxs[k], k)

    def val(self, k: int) -> Dataset:
        """the validation data of member ``k``"""
        return self._view(self._val_idxs[k], k)

    def _view(self, indices: np.ndarray, k: int) -> _MemberView:
        Y = self.dataset._Y[indices]
        if self._scalers is not None:
            Y = self._scalers[k].transform(Y)
        return _MemberView(self.dataset, indices, Y)

    def normalize_targets(self) -> list[StandardScaler]:
        """Normalize the targets of each member with a :class:`StandardScaler` fit to the raw
        targets of the member's training data.

        From then on, the training and validation data of member ``k`` have targets scaled by the
        ``k``-th scaler. The targets of :attr:`dataset` are not changed.

        Returns
        -------
        list[StandardScaler]
            the scaler of each member

        Raises
        ------
        ValueError
            if a task has no target in the training data of a member
        """
        scalers = []
        for k, idxs in enumerate(self._train_idxs):
            Y = self.dataset._Y[idxs]
            unlabeled_tasks = np.flatnonzero(~np.isfinite(Y).any(0))
            if len(unlabeled_tasks) > 0:
                raise ValueError(
                    f"The training data of member {k} have no target for task {unlabeled_tasks[0]}!"
                )
            scalers.append(StandardScaler().fit(Y))
        self._scalers = scalers

        return scalers

    def train_dataloader(
        self, batch_size: int = 64, unlabeled_batch_size: int | None = None, num_workers: int = 0
    ) -> CombinedLoader:
        """Build the training dataloader of the ensemble.

        Each step yields a list with a batch of ``batch_size`` training data of each member, drawn
        from the member's own shuffled training data, followed by a batch of
        ``unlabeled_batch_size`` unlabeled data if there are any. An epoch is a pass over the
        largest training set of a member, so the members with less training data start a new pass
        before the epoch ends. The unlabeled data are cycled: a pass over them continues into the
        next epoch. As in :func:`~chemprop.data.build_dataloader`, a final batch of a single datum
        is dropped.

        Parameters
        ----------
        batch_size : int, default=64
            the number of training data of each member in a batch
        unlabeled_batch_size : int | None, default=None
            the number of unlabeled data in a batch. If ``None``, ``batch_size`` is used.
        num_workers : int, default=0
            the number of workers used to build batches

        Returns
        -------
        CombinedLoader
            the dataloader
        """
        loaders = [
            _dataloader(
                self.train(k), batch_size, num_workers, True, len(self.train(k)) % batch_size == 1
            )
            for k in range(self.n_members)
        ]
        if self.unlabeled is not None:
            u_batch_size = unlabeled_batch_size or batch_size
            drop_last = len(self.unlabeled) % u_batch_size == 1
            unlabeled = _dataloader(self.unlabeled, u_batch_size, num_workers, True, drop_last)
            loaders.append(_CycledLoader(unlabeled, max(len(loader) for loader in loaders)))

        return CombinedLoader(loaders, mode="max_size_cycle")

    def val_dataloaders(self, batch_size: int = 64, num_workers: int = 0) -> list[DataLoader]:
        """Build the validation dataloaders of the ensemble, one for each member.

        As in :func:`~chemprop.data.build_dataloader`, a final batch of a single datum is dropped.

        Parameters
        ----------
        batch_size : int, default=64
            the batch size
        num_workers : int, default=0
            the number of workers used to build batches

        Returns
        -------
        list[DataLoader]
            the dataloader of each member, in member order
        """
        if any(len(idxs) == 1 for idxs in self._val_idxs) and batch_size > 1:
            k = next(k for k, idxs in enumerate(self._val_idxs) if len(idxs) == 1)
            raise ValueError(f"The single validation datum of member {k} would be dropped!")
        return [
            _dataloader(
                self.val(k), batch_size, num_workers, False, len(self.val(k)) % batch_size == 1
            )
            for k in range(self.n_members)
        ]


def _dataloader(
    dataset: Dataset, batch_size: int, num_workers: int, shuffle: bool, drop_last: bool
) -> DataLoader:
    if drop_last:
        logger.warning(
            f"Dropping last batch of size 1 to avoid issues with batch normalization "
            f"(dataset size = {len(dataset)}, batch_size = {batch_size})"
        )
    return DataLoader(
        dataset,
        batch_size,
        shuffle,
        num_workers=num_workers,
        collate_fn=collate_batch,
        drop_last=drop_last,
    )


class _CycledLoader:
    """Yields ``length`` batches of ``loader`` per pass. The pass over ``loader`` is continued in
    the next pass, and restarted when it ends."""

    def __init__(self, loader: DataLoader, length: int):
        self.loader = loader
        self.length = length
        self._iterator = None

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator:
        for _ in range(self.length):
            if self._iterator is None:
                self._iterator = iter(self.loader)
            try:
                batch = next(self._iterator)
            except StopIteration:
                self._iterator = iter(self.loader)
                batch = next(self._iterator)
            yield batch
