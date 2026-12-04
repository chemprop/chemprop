import io
import logging
from os import PathLike
from pathlib import Path
from typing import Iterable, Sequence

from lightning import pytorch as pl
from lightning.pytorch.trainer.states import TrainerFn
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from chemprop.data import BatchMolGraph, TrainingBatch
from chemprop.models.model import MPNN
from chemprop.models.utils import save_model
from chemprop.nn.predictors import (
    BinaryClassificationFFN,
    MulticlassClassificationFFN,
    RegressionFFN,
)
from chemprop.nn.transforms import UnscaleTransform

logger = logging.getLogger(__name__)

_SUPPORTED_PREDICTORS = (RegressionFFN, BinaryClassificationFFN, MulticlassClassificationFFN)


class EnsembleMPNN(pl.LightningModule):
    r"""An :class:`EnsembleMPNN` trains the members of an ensemble of :class:`MPNN`\s together and
    predicts the mean of their predictions.

    Each training step gets a list of batches, as yielded by
    :meth:`~chemprop.data.EnsembleDataset.train_dataloader`: a batch of training data for each
    member, followed by a batch of unlabeled data if there are any. The training loss is the sum
    of the members' losses, each calculated on the member's own batch. The members share no
    parameters, so each one is trained as if it were alone, except that gradient clipping by norm
    applies to the gradients of all members together.

    Optionally, the members are also trained to agree with each other on the unlabeled data. The
    :meth:`agreement_loss` of the unlabeled batch, times a weight, is then added to the training
    loss. The weight rises linearly from 0 to ``agreement_weight`` over the first
    ``agreement_warmup_epochs`` epochs.

    There is a validation dataloader for each member, as given by
    :meth:`~chemprop.data.EnsembleDataset.val_dataloaders`. The validation loss of member ``k`` is
    logged as ``val_loss_k`` and their mean as ``val_loss``. Use a
    :class:`~chemprop.models.MemberCheckpoint` to keep each member as it was at the epoch of its
    own lowest validation loss. After training, the ensemble itself holds the weights of the last
    epoch: to predict with the best members, load them from
    :attr:`~chemprop.models.MemberCheckpoint.best_model_paths` with :meth:`MPNN.load_from_file`.

    Parameters
    ----------
    members : Iterable[MPNN]
        the members of the ensemble. They may differ in architecture and in their scaling of the
        targets, but must have the same type of predictor, one of
        :class:`~chemprop.nn.predictors.RegressionFFN`,
        :class:`~chemprop.nn.predictors.BinaryClassificationFFN` or
        :class:`~chemprop.nn.predictors.MulticlassClassificationFFN`, and the same number of tasks
        and classes. The learning rate settings of the members are not used, only those of the
        ensemble.
    agreement_weight : float, default=0.0
        the final weight of the agreement loss in the training loss. If 0, the unlabeled data are
        not used.
    agreement_warmup_epochs : int, default=5
        the number of epochs over which the weight of the agreement loss rises linearly from 0
    warmup_epochs : int, default=2
        the number of epochs to use for the learning rate warmup
    init_lr : float, default=1e-4
        the initial learning rate
    max_lr : float, default=1e-3
        the maximum learning rate
    final_lr : float, default=1e-4
        the final learning rate

    Raises
    ------
    ValueError
        if there are no members or if their predictors are of an unsupported type, are not all of
        the same type or do not all have the same number of tasks and classes

    Examples
    --------
    Train three members, each with its own validation data and target scaling, to agree on
    unlabeled data, and save each one as it was at its best epoch:

    .. code-block:: python

        data = EnsembleDataset(dataset, val_indices, unlabeled=unlabeled)
        scalers = data.normalize_targets()
        members = ...  # MPNNs, member k with `UnscaleTransform.from_standard_scaler(scalers[k])`

        checkpointing = MemberCheckpoint("ensemble", patience=5)
        trainer = pl.Trainer(callbacks=[checkpointing], enable_checkpointing=False)
        ensemble = EnsembleMPNN(members, agreement_weight=1.0)
        trainer.fit(ensemble, data.train_dataloader(32), data.val_dataloaders())

    ``ensemble/model_k/best.pt`` is then member ``k`` at its best epoch, and ``chemprop predict
    --model-paths ensemble`` predicts with the ensemble.
    """

    def __init__(
        self,
        members: Iterable[MPNN],
        agreement_weight: float = 0.0,
        agreement_warmup_epochs: int = 5,
        warmup_epochs: int = 2,
        init_lr: float = 1e-4,
        max_lr: float = 1e-3,
        final_lr: float = 1e-4,
    ):
        super().__init__()

        self.members = nn.ModuleList(members)
        if len(self.members) == 0:
            raise ValueError("arg 'members' must not be empty!")
        self.agreement_weight = agreement_weight
        self.agreement_warmup_epochs = agreement_warmup_epochs
        self.warmup_epochs = warmup_epochs
        self.init_lr = init_lr
        self.max_lr = max_lr
        self.final_lr = final_lr

        predictors = [member.predictor for member in self.members]
        # the exact type, because subclasses such as `MveFFN` predict more than a value per task
        if type(predictors[0]) not in _SUPPORTED_PREDICTORS:
            raise ValueError(
                f"Unsupported predictor! got: {type(predictors[0]).__name__}. "
                f"expected one of: {[cls.__name__ for cls in _SUPPORTED_PREDICTORS]}"
            )
        if any(type(predictor) is not type(predictors[0]) for predictor in predictors):
            raise ValueError("All members must have the same type of predictor!")
        if any(predictor.n_tasks != predictors[0].n_tasks for predictor in predictors):
            raise ValueError("All members must have the same number of tasks!")
        if len({getattr(predictor, "n_classes", None) for predictor in predictors}) > 1:
            raise ValueError("All members must have the same number of classes!")

    def forward(
        self, bmg: BatchMolGraph, V_d: Tensor | None = None, X_d: Tensor | None = None
    ) -> Tensor:
        """Generate the mean of the members' predictions for the input molecules/reactions"""
        return torch.stack([member(bmg, V_d, X_d) for member in self.members]).mean(0)

    def agreement_loss(self, preds: Sequence[Tensor]) -> Tensor:
        r"""Calculate how much the members disagree in their predictions.

        This is the sum over the members of the mean distance between the member's prediction and
        the mean prediction of the ensemble, which is treated as a constant. For regression, the
        mean is taken in the units of the targets, and the distance is the squared error in the
        scaled units of each member. For classification, the distance is the Kullback-Leibler
        divergence

        .. math::
            D_\mathrm{KL}(\bar{p} \,\|\, p_i) = \sum_c \bar{p}_c \log \frac{\bar{p}_c}{p_{i,c}},

        where :math:`p_{i,c}` is the probability that member :math:`i` gives to class :math:`c`
        and :math:`\bar{p}_c` is its mean over the members.

        Parameters
        ----------
        preds : Sequence[Tensor]
            the output of each member's :meth:`~chemprop.nn.predictors.Predictor.train_step`, a
            tensor of shape ``b x t`` (regression and binary classification) or ``b x t x c``
            (multiclass classification), where ``b`` is the batch size, ``t`` is the number of
            tasks and ``c`` is the number of classes.

        Returns
        -------
        Tensor
            a scalar containing the disagreement
        """
        match self.members[0].predictor:
            case RegressionFFN():
                scales = [_scale_of(member) for member in self.members]
                mean = torch.stack([p * s + m for p, (m, s) in zip(preds, scales)]).mean(0)
                mean = mean.detach()
                return sum(((p - (mean - m) / s) ** 2).mean() for p, (m, s) in zip(preds, scales))
            case BinaryClassificationFFN():
                preds = torch.stack(list(preds))
                log_probs = F.logsigmoid(torch.stack([preds, -preds], dim=-1))
            case MulticlassClassificationFFN():
                log_probs = torch.stack(list(preds)).log_softmax(-1)

        return self._kl_div_from_mean(log_probs).sum(0).mean()

    @staticmethod
    def _kl_div_from_mean(log_probs: Tensor) -> Tensor:
        mean_probs = log_probs.exp().mean(0).detach().expand_as(log_probs)

        return F.kl_div(log_probs, mean_probs, reduction="none").sum(-1)

    def training_step(self, batch: list[TrainingBatch], batch_idx):
        n_members = len(self.members)
        if len(batch) not in (n_members, n_members + 1):
            raise ValueError(
                f"A training step needs a batch for each of the {n_members} members and, "
                f"optionally, a batch of unlabeled data! got: {len(batch)} batches"
            )

        losses = []
        for member, (bmg, V_d, X_d, targets, weights, lt_mask, gt_mask) in zip(self.members, batch):
            mask = targets.isfinite()
            targets = targets.nan_to_num(nan=0.0)
            preds = member.predictor.train_step(member.fingerprint(bmg, V_d, X_d))
            losses.append(member.criterion(preds, targets, mask, weights, lt_mask, gt_mask))
        loss = sum(losses)

        if self.agreement_weight > 0:
            if len(batch) == n_members:
                raise ValueError("The agreement loss needs a batch of unlabeled data!")
            bmg, V_d, X_d, *_ = batch[-1]
            preds = [m.predictor.train_step(m.fingerprint(bmg, V_d, X_d)) for m in self.members]
            weight = self.agreement_weight * self._warmup()
            loss = loss + weight * self.agreement_loss(preds)
            self.log("agreement_weight", weight, batch_size=len(bmg))

        n_labeled = sum(len(b.bmg) for b in batch[:n_members])
        self.log("train_loss", loss, batch_size=n_labeled, prog_bar=True, on_epoch=True)

        return loss

    def _warmup(self) -> float:
        warmup_steps = self.agreement_warmup_epochs * self.trainer.num_training_batches
        return min(1.0, self.global_step / warmup_steps) if warmup_steps > 0 else 1.0

    def on_validation_model_eval(self) -> None:
        self.eval()
        for member in self.members:
            member.on_validation_model_eval()

    def validation_step(self, batch: TrainingBatch, batch_idx: int = 0, dataloader_idx: int = 0):
        if dataloader_idx >= len(self.members):
            raise ValueError("Each member needs its own validation dataloader with data!")
        member = self.members[dataloader_idx]
        bmg, V_d, X_d, targets, weights, lt_mask, gt_mask = batch

        mask = targets.isfinite()
        targets = targets.nan_to_num(nan=0.0)
        preds = member.predictor.train_step(member.fingerprint(bmg, V_d, X_d))
        member.metrics[-1].update(preds, targets, mask, weights, lt_mask, gt_mask)

    def on_validation_epoch_end(self) -> None:
        if not all(member.metrics[-1].update_called for member in self.members):
            for member in self.members:
                member.metrics[-1].reset()
            raise ValueError("Each member needs its own validation dataloader with data!")

        losses = []
        for i, member in enumerate(self.members):
            losses.append(member.metrics[-1].compute())
            self.log(f"val_loss_{i}", losses[-1])
            member.metrics[-1].reset()
        self.log("val_loss", torch.stack(losses).mean(), prog_bar=True)

    def predict_step(self, batch: TrainingBatch, batch_idx: int, dataloader_idx: int = 0) -> Tensor:
        bmg, V_d, X_d, *_ = batch

        return self(bmg, V_d, X_d)

    # the optimizer and learning rate schedule of an `MPNN`, over the parameters of all members
    configure_optimizers = MPNN.configure_optimizers


def _scale_of(member: MPNN) -> tuple[Tensor | float, Tensor | float]:
    """the mean and scale of the targets of a regression member"""
    transform = member.predictor.output_transform
    if isinstance(transform, UnscaleTransform):
        return transform.mean, transform.scale
    return 0.0, 1.0


class MemberCheckpoint(pl.Callback):
    """Save each member of an :class:`EnsembleMPNN` at the epoch of its own lowest validation loss.

    Member ``k`` is saved with :func:`~chemprop.models.save_model` to ``dirpath/model_k/best.pt``
    whenever its validation loss ``val_loss_k`` reaches a new minimum, so the files are those of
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

    def setup(self, trainer: pl.Trainer, pl_module: EnsembleMPNN, stage: str) -> None:
        if stage == "fit":  # before a resumed training restores the state
            self._setup(len(pl_module.members))

    def on_fit_start(self, trainer: pl.Trainer, pl_module: EnsembleMPNN) -> None:
        if all(epoch < 0 for epoch in self.best_epochs) and any(
            self.dirpath.glob("model_*/best.pt")
        ):
            raise FileExistsError(f"'{self.dirpath}' already holds the members of an ensemble!")

    def on_fit_end(self, trainer: pl.Trainer, pl_module: EnsembleMPNN) -> None:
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
    def on_validation_end(self, trainer: pl.Trainer, pl_module: EnsembleMPNN) -> None:
        if trainer.sanity_checking or trainer.state.fn != TrainerFn.FITTING:
            return
        if len(self.best_epochs) != len(pl_module.members):
            self._setup(len(pl_module.members))

        epoch = trainer.current_epoch
        for k, member in enumerate(pl_module.members):
            if self._frozen[k]:
                continue
            loss = float(trainer.callback_metrics[f"val_loss_{k}"])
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
