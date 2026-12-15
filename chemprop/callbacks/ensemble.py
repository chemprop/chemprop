import io
import logging
from os import PathLike
from pathlib import Path

from lightning.pytorch import Callback, Trainer
from lightning.pytorch.trainer.states import TrainerFn
import torch

from chemprop.models import MPNN, EnsembleMPNN, save_model

logger = logging.getLogger(__name__)


class EnsembleMemberCheckpoint(Callback):
    """Save each member of an :class:`~chemprop.models.EnsembleMPNN` at the epoch of its own best
    validation score, by default its lowest validation loss.

    Member ``k`` is saved with :func:`~chemprop.models.save_model` to ``dirpath/model_k/best.pt``
    whenever its score ``member{k}_{monitor}`` improves on its best one, so the files are those of
    an ensemble of separately trained models, and ``chemprop predict --model-paths dirpath`` gives
    the predictions of the ensemble. With ``patience``, a member whose score has not improved by
    more than ``min_delta`` for ``patience`` epochs is not saved again, and training stops when
    this is the case for every member. So, as in ``chemprop train``, ``min_delta`` affects when a
    member stops, not which epoch is saved. Validation outside of
    :meth:`~lightning.pytorch.Trainer.fit` saves nothing. The state of the callback is saved in
    Lightning checkpoints, so training can be resumed. Members already in ``dirpath`` are
    overwritten.

    Parameters
    ----------
    dirpath : PathLike
        the directory to save the members in
    patience : int | None, default=None
        the number of epochs without an improvement by more than ``min_delta`` after which a
        member is no longer saved. If ``None``, every member is saved at its best epoch over the
        whole training.
    output_columns : list[str] | None, default=None
        the names of the targets, saved with each member
    monitor : str, default="val_loss"
        the validation metric of a member to monitor, as :class:`~chemprop.models.EnsembleMPNN`
        logs it without the ``member{k}_`` prefix, e.g., ``"val/rmse"``
    mode : str, default="min"
        ``"min"`` if a lower value of the metric is better and ``"max"`` if a higher one is
    min_delta : float, default=0.0
        the least change of the metric that restarts the patience

    Attributes
    ----------
    best_epochs : list[int]
        the epoch at which each member was saved, or -1 if it was never saved
    best_scores : list[float]
        the value of the monitored metric of each member at that epoch
    best_model_paths : list[Path]
        the file of each member
    """

    def __init__(
        self,
        dirpath: PathLike,
        patience: int | None = None,
        output_columns: list[str] | None = None,
        monitor: str = "val_loss",
        mode: str = "min",
        min_delta: float = 0.0,
    ):
        if mode not in ("min", "max"):
            raise ValueError(f"arg 'mode' must be 'min' or 'max'! got: '{mode}'")
        self.dirpath = Path(dirpath)
        self.patience = patience
        self.output_columns = output_columns
        self.monitor = monitor
        self.min_delta = min_delta
        self._sign = 1 if mode == "min" else -1
        self.best_epochs: list[int] = []
        self.best_scores: list[float] = []
        self.best_model_paths: list[Path] = []
        self._frozen: list[bool] = []
        self._patience_epochs: list[int] = []
        self._patience_scores: list[float] = []

    def setup(self, trainer: Trainer, pl_module: EnsembleMPNN, stage: str) -> None:
        if stage == "fit":  # before a resumed training restores the state
            n_members = len(pl_module.members)
            self.best_epochs = [-1] * n_members
            self.best_scores = [self._sign * float("inf")] * n_members
            self.best_model_paths = [
                self.dirpath / f"model_{k}" / "best.pt" for k in range(n_members)
            ]
            self._frozen = [False] * n_members
            self._patience_epochs = list(self.best_epochs)
            self._patience_scores = list(self.best_scores)

    def on_fit_end(self, trainer: Trainer, pl_module: EnsembleMPNN) -> None:
        for k, epoch in enumerate(self.best_epochs):
            if epoch < 0:
                logger.warning(
                    f"Member {k} never improved on its '{self.monitor}' and was not saved!"
                )

    def state_dict(self) -> dict:
        return {
            "best_epochs": self.best_epochs,
            "best_scores": self.best_scores,
            "frozen": self._frozen,
            "patience_epochs": self._patience_epochs,
            "patience_scores": self._patience_scores,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.best_epochs = list(state_dict["best_epochs"])
        self.best_scores = list(state_dict["best_scores"])
        self._frozen = list(state_dict["frozen"])
        self._patience_epochs = list(state_dict["patience_epochs"])
        self._patience_scores = list(state_dict["patience_scores"])

    # `EnsembleMPNN` logs the validation metrics in its `on_validation_epoch_end`, which Lightning
    # calls after that of the callbacks, so they are read here
    def on_validation_end(self, trainer: Trainer, pl_module: EnsembleMPNN) -> None:
        if trainer.sanity_checking or trainer.state.fn != TrainerFn.FITTING:
            return

        epoch = trainer.current_epoch
        for k, member in enumerate(pl_module.members):
            if self._frozen[k]:
                continue
            score = float(trainer.callback_metrics[f"member{k}_{self.monitor}"])
            if self._sign * (self.best_scores[k] - score) > 0:
                self.best_epochs[k], self.best_scores[k] = epoch, score
                self.best_model_paths[k].parent.mkdir(parents=True, exist_ok=True)
                _save_on_cpu(self.best_model_paths[k], member, self.output_columns)
            if self._sign * (self._patience_scores[k] - score) > self.min_delta:
                self._patience_epochs[k], self._patience_scores[k] = epoch, score
            elif self.patience is not None and epoch - self._patience_epochs[k] >= self.patience:
                self._frozen[k] = True

        if all(self._frozen):
            trainer.should_stop = True


def _save_on_cpu(path: Path, member: MPNN, output_columns: list[str] | None) -> None:
    """Save ``member`` with :func:`~chemprop.models.save_model`, with all tensors on the CPU, as
    ``chemprop train`` saves its models"""
    buffer = io.BytesIO()
    save_model(buffer, member, output_columns)
    buffer.seek(0)
    torch.save(torch.load(buffer, map_location="cpu", weights_only=False), path)
