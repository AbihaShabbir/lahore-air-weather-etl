"""Turn the Project 2 data into PyTorch tensors and DataLoaders.

    database -> ml/data.py (same classes, features, train/test split with 24 h gap)
             -> Project 2 preprocessor, fitted on the TRAINING part only
             -> training part split again by time: fit set (older) | 24 h gap | validation set (newest 20%)
             -> float32 tensors -> DataLoaders

The test set is prepared (transformed only, never fitted on) but NOT used in this step.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from ml import data, features
from ml import ml_config as mc

from . import dl_config as dc

CLASS_TO_INDEX = {c: i for i, c in enumerate(mc.CLASS_NAMES)}


@dataclass
class TorchData:
    preprocessor: object          # the fitted ColumnTransformer from Project 2
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray            # kept for the final evaluation in a later step: NOT used here
    y_test: np.ndarray
    fit_times: tuple
    val_times: tuple
    n_features: int


def to_index(labels: pd.Series) -> np.ndarray:
    """Class names -> integers 0..3 (the order of ml_config.CLASS_NAMES)."""
    return labels.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)


def load() -> TorchData:
    _, train, test = data.get_data()       # same split as Project 2 (newest 20% = test)

    # Preprocessing is learned from the training part only, then re-used unchanged.
    pre = features.build_preprocessor()
    X_train = pre.fit_transform(train[mc.FEATURES]).astype(np.float32)
    X_test = pre.transform(test[mc.FEATURES]).astype(np.float32)

    # Validation = newest 20% of the TRAINING part, after a 24 h gap (same rule as the test split).
    train = train.reset_index(drop=True)
    fit_part, val_part = data.chronological_split(train)
    y_train = to_index(train["severity"])

    return TorchData(
        preprocessor=pre,
        X_fit=X_train[fit_part.index], y_fit=y_train[fit_part.index],
        X_val=X_train[val_part.index], y_val=y_train[val_part.index],
        X_test=X_test, y_test=to_index(test["severity"]),
        fit_times=(fit_part["time"].min(), fit_part["time"].max()),
        val_times=(val_part["time"].min(), val_part["time"].max()),
        n_features=X_train.shape[1],
    )


def loaders(d: TorchData, batch_size: int):
    """DataLoaders for the fit set (shuffled) and the validation set (kept in time order)."""
    fit_ds = TensorDataset(torch.from_numpy(d.X_fit), torch.from_numpy(d.y_fit))
    val_ds = TensorDataset(torch.from_numpy(d.X_val), torch.from_numpy(d.y_val))
    g = torch.Generator().manual_seed(dc.SEED)          # same shuffling order on every run
    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    return fit_loader, val_loader
