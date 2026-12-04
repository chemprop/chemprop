from lightning import pytorch as pl
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from chemprop import nn
from chemprop.data import EnsembleDataset, MoleculeDatapoint, MoleculeDataset, collate_batch
from chemprop.models import MPNN, EnsembleMPNN

SMIS = ["C", "CC", "CCC", "CCCC", "CO", "CCO", "CCCO", "CN", "CCN", "CCCN", "CCl"]


def member(predictor=None):
    predictor = predictor or nn.RegressionFFN(input_dim=16)
    return MPNN(nn.BondMessagePassing(d_h=16), nn.MeanAggregation(), predictor)


def dataset(Y=None, smis=SMIS):
    Y = [None] * len(smis) if Y is None else Y
    return MoleculeDataset([MoleculeDatapoint.from_smi(s, y) for s, y in zip(smis, Y)])


def batch_of(Y, smis):
    return collate_batch(dataset(Y, smis))


def test_agreement_loss_regression_uses_each_members_scale_and_a_constant_target():
    scaled = [nn.UnscaleTransform([1.0], [2.0]), nn.UnscaleTransform([0.0], [1.0])]
    ensemble = EnsembleMPNN(
        [member(nn.RegressionFFN(input_dim=16, output_transform=t)) for t in scaled]
    )
    preds = [torch.tensor([[0.5]], requires_grad=True), torch.tensor([[3.0]], requires_grad=True)]

    loss = ensemble.agreement_loss(preds)
    loss.backward()

    # raw mean ((0.5 * 2 + 1) + 3.0) / 2 = 2.5, i.e., 0.75 and 2.5 in the members' scaled units
    assert loss.item() == pytest.approx((0.5 - 0.75) ** 2 + (3.0 - 2.5) ** 2)
    assert preds[0].grad.item() == pytest.approx(2 * (0.5 - 0.75))


@pytest.mark.parametrize(
    "predictor, shape",
    [
        (lambda: nn.RegressionFFN(input_dim=16, n_tasks=2), (4, 2)),
        (lambda: nn.BinaryClassificationFFN(input_dim=16, n_tasks=2), (4, 2)),
        (lambda: nn.MulticlassClassificationFFN(input_dim=16, n_classes=3), (4, 1, 3)),
    ],
)
def test_agreement_loss_is_zero_only_for_equal_predictions(predictor, shape):
    ensemble = EnsembleMPNN([member(predictor()) for _ in range(3)])
    same = torch.randn(shape)

    assert ensemble.agreement_loss([same] * 3).item() == pytest.approx(0, abs=1e-6)
    assert ensemble.agreement_loss([torch.randn(shape) for _ in range(3)]).item() > 0


def test_training_step_gives_each_member_its_own_batch():
    ensemble = EnsembleMPNN([member(), member()])
    batches = [batch_of([[1.0]] * 4, SMIS[:4]), batch_of([[-1.0]] * 4, SMIS[4:8])]

    loss = ensemble.training_step(batches, 0)

    expected = sum(m.training_step(b, 0) for m, b in zip(ensemble.members, batches))
    torch.testing.assert_close(loss, expected)


class WeightRecorder(pl.Callback):
    def __init__(self):
        self.weights = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.weights.append(float(trainer.callback_metrics["agreement_weight"]))


def fit(ensemble, data, callbacks=(), max_epochs=2):
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
        num_sanity_val_steps=0,
        callbacks=list(callbacks),
    )
    trainer.fit(ensemble, data.train_dataloader(4), data.val_dataloaders())
    return trainer


def test_agreement_weight_warms_up_linearly():
    labeled = dataset(np.arange(11.0)[:, None])
    data = EnsembleDataset(labeled, [[0, 1], [2, 3]], unlabeled=dataset(None, SMIS[:6]))
    recorder = WeightRecorder()
    ensemble = EnsembleMPNN([member(), member()], agreement_weight=0.4, agreement_warmup_epochs=1)

    fit(ensemble, data, [recorder])

    assert recorder.weights == pytest.approx([0.0, 0.2, 0.4, 0.4])

    without_unlabeled = EnsembleDataset(labeled, [[0, 1], [2, 3]])
    with pytest.raises(ValueError, match="unlabeled"):
        fit(EnsembleMPNN([member(), member()], agreement_weight=0.4), without_unlabeled)


def test_validation_scores_member_k_on_loader_k():
    targets = [[[1.0]] * 3, [[-2.0]] * 3]
    loaders = [
        DataLoader(dataset(targets[0], SMIS[:3]), 3, collate_fn=collate_batch),
        DataLoader(dataset(targets[1], SMIS[3:6]), 3, collate_fn=collate_batch),
    ]
    ensemble = EnsembleMPNN([member(), member()])
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="cpu")

    metrics = trainer.validate(ensemble, loaders, verbose=False)[0]

    ensemble.on_validation_model_eval()
    for k, (m, loader) in enumerate(zip(ensemble.members, loaders)):
        expected = m.training_step(next(iter(loader)), 0).item()  # in eval mode, the same arithmetic as the metric
        assert metrics[f"val_loss_{k}"] == pytest.approx(expected, rel=1e-5)
    assert metrics["val_loss"] == pytest.approx((metrics["val_loss_0"] + metrics["val_loss_1"]) / 2)

    with pytest.raises(ValueError, match="validation"):
        trainer.validate(ensemble, loaders[:1], verbose=False)


@pytest.mark.parametrize(
    "predictors, error",
    [
        ([], "empty"),
        ([nn.MveFFN(input_dim=16)], "Unsupported"),
        ([nn.RegressionFFN(input_dim=16), nn.BinaryClassificationFFN(input_dim=16)], "type"),
        ([nn.RegressionFFN(input_dim=16), nn.RegressionFFN(input_dim=16, n_tasks=2)], "tasks"),
        (
            [
                nn.MulticlassClassificationFFN(input_dim=16, n_classes=2),
                nn.MulticlassClassificationFFN(input_dim=16, n_classes=3),
            ],
            "classes",
        ),
    ],
)
def test_invalid_members(predictors, error):
    with pytest.raises(ValueError, match=error):
        EnsembleMPNN([member(p) for p in predictors])
