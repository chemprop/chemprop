from lightning import pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader

from chemprop import nn
from chemprop.data import EnsembleDataset, MoleculeDatapoint, MoleculeDataset, collate_batch
from chemprop.models import MPNN, EnsembleMPNN, MemberCheckpoint

N_MEMBERS = 3


def split(smis, Y):
    """60 labeled training molecules, 20 unlabeled ones and 20 test molecules"""
    labeled = MoleculeDataset([MoleculeDatapoint.from_smi(s, y) for s, y in zip(smis[:60], Y[:60])])
    unlabeled = MoleculeDataset([MoleculeDatapoint.from_smi(s) for s in smis[60:80]])
    test = MoleculeDataset([MoleculeDatapoint.from_smi(s) for s in smis[80:100]])
    for dataset in (labeled, unlabeled, test):
        dataset.cache = True
    val_indices = np.array_split(np.random.default_rng(0).permutation(60), 5)[:N_MEMBERS]
    return EnsembleDataset(labeled, val_indices, unlabeled), test


def train(data, members, dirpath):
    checkpoint = MemberCheckpoint(dirpath, patience=5)
    trainer = pl.Trainer(
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
        max_epochs=3,
        callbacks=[checkpoint],
    )
    ensemble = EnsembleMPNN(members, agreement_weight=1.0, agreement_warmup_epochs=1)
    trainer.fit(ensemble, data.train_dataloader(16), data.val_dataloaders())
    return trainer, checkpoint


def predict(paths, test):
    loader = DataLoader(test, 64, collate_fn=collate_batch)
    members = [MPNN.load_from_file(path).eval() for path in paths]
    with torch.no_grad():
        return torch.stack([m(next(iter(loader)).bmg) for m in members]).mean(0)


def test_regression_with_agreement_trains_and_saves_members(tmp_path, mol_regression_data):
    data, test = split(*mol_regression_data)
    scalers = data.normalize_targets()
    members = [
        MPNN(
            nn.BondMessagePassing(),
            nn.MeanAggregation(),
            nn.RegressionFFN(output_transform=nn.UnscaleTransform.from_standard_scaler(s)),
        )
        for s in scalers
    ]

    trainer, checkpoint = train(data, members, tmp_path)

    assert trainer.num_training_batches == 3  # 48 training molecules per member, 16 per batch
    assert all(path.exists() for path in checkpoint.best_model_paths)
    preds = predict(checkpoint.best_model_paths, test)
    Y = data.dataset._Y
    assert preds.shape == (20, 1) and torch.isfinite(preds).all()
    assert Y.min() <= preds.mean().item() <= Y.max()  # in the units of the targets


def test_binary_classification_with_agreement_predicts_probabilities(
    tmp_path, mol_classification_data
):
    data, test = split(*mol_classification_data)
    members = [
        MPNN(nn.BondMessagePassing(), nn.MeanAggregation(), nn.BinaryClassificationFFN())
        for _ in range(N_MEMBERS)
    ]

    _, checkpoint = train(data, members, tmp_path)

    preds = predict(checkpoint.best_model_paths, test)
    assert preds.shape == (20, 1) and ((0 <= preds) & (preds <= 1)).all()
