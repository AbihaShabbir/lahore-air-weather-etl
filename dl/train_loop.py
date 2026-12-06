"""Training and evaluation loops, early stopping, and MLflow logging per epoch."""
import copy
import random

import mlflow
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from . import dl_config as dc


def seed_everything(seed: int = dc.SEED):
    """Same seed for Python, NumPy and PyTorch, so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(y: np.ndarray, n_classes: int = 4) -> torch.Tensor:
    """Rare classes get a bigger weight: weight = n_rows / (n_classes * rows_of_that_class)."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = len(y) / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_one_epoch(model, loader, loss_fn, optimizer) -> float:
    """One pass over the fit set. Returns the average training loss."""
    model.train()                          # dropout ON
    total, n = 0.0, 0
    for X, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()                    # compute gradients
        optimizer.step()                   # update the weights
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def evaluate(model, loader, loss_fn):
    """Loss and macro F1 on a data set, without changing the model."""
    model.eval()                           # dropout OFF
    total, n, preds, ys = 0.0, 0, [], []
    with torch.no_grad():                  # no gradients needed: faster, less memory
        for X, y in loader:
            logits = model(X)
            total += loss_fn(logits, y).item() * len(y)
            n += len(y)
            preds.append(logits.argmax(dim=1).numpy())
            ys.append(y.numpy())
    y_true, y_pred = np.concatenate(ys), np.concatenate(preds)
    # Macro F1 over the classes that occur (same as scikit-learn's "f1_macro" used in Project 2),
    # so a class missing from a short validation window does not count as F1 = 0.
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return total / n, float(f1)


def fit(model, fit_loader, val_loader, y_fit, lr, weight_decay,
        max_epochs=dc.MAX_EPOCHS, patience=dc.PATIENCE, log_to_mlflow=True) -> dict:
    """Train with early stopping on validation macro F1; the model ends with its BEST weights."""
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_fit))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_f1, best_epoch, best_state, waited = -1.0, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, fit_loader, loss_fn, optimizer)
        val_loss, val_f1 = evaluate(model, val_loader, loss_fn)
        for k, v in (("train_loss", train_loss), ("val_loss", val_loss), ("val_macro_f1", val_f1)):
            history[k].append(v)
            if log_to_mlflow:
                mlflow.log_metric(k, v, step=epoch)

        if val_f1 > best_f1:               # new best -> remember these weights
            best_f1, best_epoch, waited = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= patience:         # no improvement for PATIENCE epochs -> stop
                break

    model.load_state_dict(best_state)      # go back to the best epoch
    return {"history": history, "best_val_macro_f1": best_f1, "best_epoch": best_epoch,
            "epochs_run": len(history["train_loss"])}


def fit_fixed(model, loader, y, lr, weight_decay, epochs: int, log_to_mlflow=True) -> list:
    """Final training: a FIXED number of epochs on all training data (no validation set,
    so no early stopping). The number of epochs comes from cross-validation."""
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, loader, loss_fn, optimizer)
        losses.append(loss)
        if log_to_mlflow:
            mlflow.log_metric("train_loss", loss, step=epoch)
    return losses
