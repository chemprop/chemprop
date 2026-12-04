from typing import Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from chemprop.data.datasets import Datum, MoleculeDataset, ReactionDataset

_SUPPORTED_DATASETS = (MoleculeDataset, ReactionDataset)


class _MemberView(Dataset):
    """The rows ``indices`` of ``dataset``, with the targets ``Y``"""

    def __init__(self, dataset: MoleculeDataset | ReactionDataset, indices: np.ndarray, Y: np.ndarray):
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
