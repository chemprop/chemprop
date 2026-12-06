from lightning import pytorch as pl
from lightning.pytorch.trainer.states import TrainerFn, TrainerState
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from chemprop import nn
from chemprop.callbacks import EnsembleMemberCheckpoint
from chemprop.conf import LIGHTNING_26_COMPAT_ARGS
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
    scaled = nn.RegressionFFN(input_dim=16, output_transform=nn.UnscaleTransform([1.0], [2.0]))
    ensemble = EnsembleMPNN([member(scaled), member()])  # the second member has no scaler
    preds = [torch.tensor([[0.5]], requires_grad=True), torch.tensor([[3.0]], requires_grad=True)]

    loss = ensemble.agreement_loss(preds)
    loss.backward()

    # raw mean ((0.5 * 2 + 1) + 3.0) / 2 = 2.5, i.e., 0.75 and 2.5 in the members' scaled units
    assert loss.item() == pytest.approx((0.5 - 0.75) ** 2 + (3.0 - 2.5) ** 2)
    assert preds[0].grad.item() == pytest.approx(2 * (0.5 - 0.75))


@pytest.mark.parametrize(
    "predictor, shape, to_probs, factor",
    [
        (lambda: nn.RegressionFFN(input_dim=16, n_tasks=2), (4, 2), lambda x: x, 2),
        (lambda: nn.BinaryClassificationFFN(input_dim=16, n_tasks=2), (4, 2), torch.sigmoid, 1),
        (
            lambda: nn.MulticlassClassificationFFN(input_dim=16, n_classes=3),
            (4, 1, 3),
            lambda x: x.softmax(-1),
            1,
        ),
    ],
)
def test_agreement_loss_pulls_each_member_toward_the_constant_mean(
    predictor, shape, to_probs, factor
):
    ensemble = EnsembleMPNN([member(predictor()) for _ in range(3)])
    same = torch.randn(shape)
    preds = [torch.randn(shape, requires_grad=True) for _ in range(3)]

    ensemble.agreement_loss(preds).backward()

    assert ensemble.agreement_loss([same] * 3).item() == pytest.approx(0, abs=1e-6)
    probs = [to_probs(p.detach()) for p in preds]
    mean = torch.stack(probs).mean(0)
    for p, prob in zip(preds, probs):  # the gradient of the loss with the mean held constant
        torch.testing.assert_close(p.grad, factor * (prob - mean) / (shape[0] * shape[1]))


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


def fit(ensemble, data, callbacks=(), max_epochs=2, ckpt_path=None):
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
    trainer.fit(
        ensemble,
        data.train_dataloader(4),
        data.val_dataloaders(),
        ckpt_path=ckpt_path,
        **LIGHTNING_26_COMPAT_ARGS,
    )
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
        # in eval mode, the same arithmetic as the metric
        expected = m.training_step(next(iter(loader)), 0).item()
        assert metrics[f"member{k}_val_loss"] == pytest.approx(expected, rel=1e-5)
    for name in ("val_loss", f"val/{ensemble.members[0].metrics[0].alias}"):
        member_values = [metrics[f"member{k}_{name}"] for k in range(2)]
        assert metrics[name] == pytest.approx(sum(member_values) / 2)

    with pytest.raises(ValueError, match="validation"):
        trainer.validate(ensemble, loaders[:1], verbose=False)
    with pytest.raises(ValueError, match="validation"):
        trainer.validate(ensemble, loaders + loaders[:1], verbose=False)


def test_prediction_and_test_metrics_are_those_of_the_mean_of_the_members(tmp_path):
    scaled = nn.RegressionFFN(input_dim=16, output_transform=nn.UnscaleTransform([1.0], [2.0]))
    ensemble = EnsembleMPNN([member(scaled), member()])
    loader = DataLoader(dataset([[1.0]] * 5, SMIS[:5]), 5, collate_fn=collate_batch)
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="cpu")

    preds = trainer.predict(ensemble, loader)[0]
    metrics = trainer.test(ensemble, loader, verbose=False)[0]

    bmg = next(iter(loader)).bmg
    expected = torch.stack([m.eval()(bmg) for m in ensemble.members]).mean(0)
    torch.testing.assert_close(preds, expected)
    mse = ((expected - 1.0) ** 2).mean().item()
    assert metrics[f"test/{ensemble.members[0].metrics[0].alias}"] == pytest.approx(mse, rel=1e-5)

    trainer.save_checkpoint(tmp_path / "ensemble.ckpt")
    reloaded = EnsembleMPNN.load_from_checkpoint(tmp_path / "ensemble.ckpt", None, None)
    torch.testing.assert_close(trainer.predict(reloaded, loader)[0], expected)
    assert reloaded.hparams["agreement_weight"] == ensemble.hparams["agreement_weight"]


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


class StubTrainer:
    def __init__(self):
        self.sanity_checking = False
        self.state = TrainerState(fn=TrainerFn.FITTING)
        self.should_stop = False
        self.current_epoch = 0
        self.callback_metrics = {}


def run_epochs(checkpoint, ensemble, losses, trainer=None, start=0, monitor="val_loss"):
    """Feed one value of the monitored metric per member and epoch, changing the weights between
    epochs"""
    if trainer is None:
        trainer = StubTrainer()
        checkpoint.setup(trainer, ensemble, "fit")
    for epoch, epoch_losses in enumerate(losses, start):
        with torch.no_grad():
            for member in ensemble.members:
                member.predictor.ffn[-1][-1].bias.fill_(epoch)
        trainer.current_epoch = epoch
        trainer.callback_metrics = {
            f"member{k}_{monitor}": torch.tensor(v) for k, v in enumerate(epoch_losses)
        }
        checkpoint.on_validation_end(trainer, ensemble)
    return trainer


def test_each_member_is_saved_at_its_own_best_epoch(tmp_path):
    ensemble = EnsembleMPNN([member(), member(), member()])
    checkpoint = EnsembleMemberCheckpoint(tmp_path)
    nan = float("nan")  # never an improvement

    run_epochs(checkpoint, ensemble, [[3.0, 3.0, nan], [2.0, 4.0, nan], [5.0, 1.0, nan]])

    assert checkpoint.best_epochs == [1, 2, -1]
    assert checkpoint.best_model_paths == [tmp_path / f"model_{k}" / "best.pt" for k in range(3)]
    saved = MPNN.load_from_file(checkpoint.best_model_paths[0])
    assert saved.predictor.ffn[-1][-1].bias.item() == 1.0
    assert not checkpoint.best_model_paths[2].exists()


def test_a_member_out_of_patience_is_frozen_and_training_stops_when_all_are(tmp_path):
    ensemble = EnsembleMPNN([member(), member()])
    checkpoint = EnsembleMemberCheckpoint(tmp_path, patience=1)

    trainer = run_epochs(checkpoint, ensemble, [[1.0, 1.0], [2.0, 0.5], [0.5, 0.4]])

    assert checkpoint.best_epochs == [0, 2] and not trainer.should_stop
    trainer.sanity_checking = True
    run_epochs(checkpoint, ensemble, [[0.1, 0.1]], trainer)
    assert checkpoint.best_epochs == [0, 2]
    trainer.sanity_checking = False
    run_epochs(checkpoint, ensemble, [[0.1, 0.5]], trainer, start=3)
    assert checkpoint.best_epochs == [0, 2] and trainer.should_stop


def test_checkpoint_monitors_a_metric_in_a_mode_with_a_min_delta(tmp_path):
    ensemble = EnsembleMPNN([member(), member()])
    checkpoint = EnsembleMemberCheckpoint(
        tmp_path, patience=1, monitor="val/r2", mode="max", min_delta=0.5
    )

    # any improvement is saved, but only one by more than min_delta restarts the patience
    trainer = run_epochs(
        checkpoint, ensemble, [[1.0, 1.0], [1.25, 3.0], [1.75, 2.0]], monitor="val/r2"
    )

    assert checkpoint.best_epochs == [1, 1] and checkpoint.best_scores == [1.25, 3.0]
    assert trainer.should_stop
    with pytest.raises(ValueError):
        EnsembleMemberCheckpoint(tmp_path, mode="lowest")


def fit_with_checkpoint(dirpath, max_epochs, ckpt_path=None):
    data = EnsembleDataset(dataset(np.arange(11.0)[:, None]), [[0, 1], [2, 3]])
    checkpoint, ensemble = EnsembleMemberCheckpoint(dirpath), EnsembleMPNN([member(), member()])
    trainer = fit(ensemble, data, [checkpoint], max_epochs, ckpt_path)
    return trainer, ensemble, data, checkpoint


def test_checkpoint_acts_only_while_fitting_and_survives_a_resume(tmp_path):
    trainer, ensemble, data, checkpoint = fit_with_checkpoint(tmp_path / "members", 2)
    trainer.save_checkpoint(tmp_path / "last.ckpt")
    best = list(checkpoint.best_scores)

    checkpoint.best_scores = [float("inf")] * 2  # any loss would be an improvement while fitting
    trainer.validate(ensemble, data.val_dataloaders(), verbose=False)
    assert checkpoint.best_scores == [float("inf")] * 2

    # resuming at the last epoch trains no further: the state comes from the checkpoint
    _, _, _, resumed = fit_with_checkpoint(tmp_path / "members", 2, tmp_path / "last.ckpt")
    assert resumed.best_scores == best


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_members_are_saved_on_the_cpu(tmp_path):
    ensemble = EnsembleMPNN([member()]).cuda()
    checkpoint = EnsembleMemberCheckpoint(tmp_path)

    run_epochs(checkpoint, ensemble, [[1.0]])

    state_dict = torch.load(checkpoint.best_model_paths[0], weights_only=False)["state_dict"]
    assert all(t.device.type == "cpu" for t in state_dict.values())
    assert next(ensemble.parameters()).is_cuda
