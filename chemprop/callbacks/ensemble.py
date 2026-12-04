import io
import logging
from os import PathLike
from pathlib import Path

from lightning.pytorch import Callback, Trainer
from lightning.pytorch.trainer.states import TrainerFn
import torch

from chemprop.models import MPNN, EnsembleMPNN, save_model

logger = logging.getLogger(__name__)


class MemberCheckpoint(Callback):
    """Save each member of an :class:`EnsembleMPNN` at the epoch of its own lowest validation loss.

    Member ``k`` is saved with :func:`~chemprop.models.save_model` to ``dirpath/model_k/best.pt``
    whenever its validation loss ``member{k}_val_loss`` reaches a new minimum, so the files are those of
    an ensemble of separately trained models, and ``chemprop predict --model-paths dirpath`` gives
    the predictions of the ensemble. With ``patience``, a member whose validation loss has not
    improved for ``patience`` epochs is not saved again, and training stops when this is the case
    for every member. Validation outside of :meth:`~lightning.pytorch.Trainer.fit` saves nothing.
    The state of the callback is saved in Lightning checkpoints, so training can be resumed, but a
    new training raises an error if ``dirpath`` already holds members.

    Parameters
    ----------
    dirpath : PathLike
        the directory to save the members in
    patience : int | None, default=None
        the number of epochs without improvement after which a member is no longer saved. If
        ``None``, every member is saved at its best epoch over the whole training.
    output_columns : list[str] | None, default=None
        the names of the targets, saved with each member

    Attributes
    ----------
    best_epochs : list[int]
        the epoch at which each member was saved, or -1 if it was never saved
    best_losses : list[float]
        the validation loss of each member at that epoch
    best_model_paths : list[Path]
        the file of each member
    """

    def __init__(
        self,
        dirpath: PathLike,
        patience: int | None = None,
        output_columns: list[str] | None = None,
    ):
        self.dirpath = Path(dirpath)
        self.patience = patience
        self.output_columns = output_columns
        self.best_epochs: list[int] = []
        self.best_losses: list[float] = []
        self.best_model_paths: list[Path] = []
        self._frozen: list[bool] = []

    def setup(self, trainer: Trainer, pl_module: EnsembleMPNN, stage: str) -> None:
        if stage == "fit":  # before a resumed training restores the state
            self._setup(len(pl_module.members))

    def on_fit_start(self, trainer: Trainer, pl_module: EnsembleMPNN) -> None:
        if all(epoch < 0 for epoch in self.best_epochs) and any(
            self.dirpath.glob("model_*/best.pt")
        ):
            raise FileExistsError(f"'{self.dirpath}' already holds the members of an ensemble!")

    def on_fit_end(self, trainer: Trainer, pl_module: EnsembleMPNN) -> None:
        for k, epoch in enumerate(self.best_epochs):
            if epoch < 0:
                logger.warning(
                    f"Member {k} never improved on its validation loss and was not saved!"
                )

    def state_dict(self) -> dict:
        return {
            "best_epochs": self.best_epochs,
            "best_losses": self.best_losses,
            "frozen": self._frozen,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.best_epochs = list(state_dict["best_epochs"])
        self.best_losses = list(state_dict["best_losses"])
        self._frozen = list(state_dict["frozen"])

    def _setup(self, n_members: int) -> None:
        self.best_epochs = [-1] * n_members
        self.best_losses = [float("inf")] * n_members
        self.best_model_paths = [self.dirpath / f"model_{k}" / "best.pt" for k in range(n_members)]
        self._frozen = [False] * n_members

    # `EnsembleMPNN` logs the validation losses in its `on_validation_epoch_end`, which Lightning
    # calls after that of the callbacks, so they are read here
    def on_validation_end(self, trainer: Trainer, pl_module: EnsembleMPNN) -> None:
        if trainer.sanity_checking or trainer.state.fn != TrainerFn.FITTING:
            return
        if len(self.best_epochs) != len(pl_module.members):
            self._setup(len(pl_module.members))

        epoch = trainer.current_epoch
        for k, member in enumerate(pl_module.members):
            if self._frozen[k]:
                continue
            loss = float(trainer.callback_metrics[f"member{k}_val_loss"])
            if loss < self.best_losses[k]:
                self.best_epochs[k], self.best_losses[k] = epoch, loss
                self.best_model_paths[k].parent.mkdir(parents=True, exist_ok=True)
                _save_on_cpu(self.best_model_paths[k], member, self.output_columns)
            elif self.patience is not None and epoch - self.best_epochs[k] >= self.patience:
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
