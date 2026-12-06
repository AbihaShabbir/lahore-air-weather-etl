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
    # copy=True: pandas 3 hands out read-only arrays, and PyTorch tensors need writable memory
    return labels.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64, copy=True)


def frames():
    """The Project 2 train and test DataFrames (time-ordered, 24 h gap between them)."""
    _, train, test = data.get_data()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def fit_transform(train_rows: pd.DataFrame):
    """A NEW Project 2 preprocessor, fitted on these rows only. Returns (preprocessor, X, y)."""
    pre = features.build_preprocessor()
    X = pre.fit_transform(train_rows[mc.FEATURES]).astype(np.float32)
    return pre, X, to_index(train_rows["severity"])


def transform(pre, rows: pd.DataFrame):
    """Apply an already-fitted preprocessor (no fitting). Returns (X, y)."""
    return pre.transform(rows[mc.FEATURES]).astype(np.float32), to_index(rows["severity"])


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    if shuffle:                                          # seeded: same order on every run
        return DataLoader(ds, batch_size=batch_size, shuffle=True,
                          generator=torch.Generator().manual_seed(dc.SEED))
    return DataLoader(ds, batch_size=1024, shuffle=False)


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
    return (make_loader(d.X_fit, d.y_fit, batch_size, shuffle=True),
            make_loader(d.X_val, d.y_val, batch_size, shuffle=False))
