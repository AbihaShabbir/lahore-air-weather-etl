"""The neural network: a multi-layer perceptron (MLP).

    17 inputs -> [Linear -> ReLU -> Dropout] x (number of hidden layers) -> Linear -> 4 scores

The 4 outputs are raw scores (logits), one per severity class. CrossEntropyLoss turns them
into probabilities while training; at prediction time the class with the highest score wins.
"""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_inputs: int, hidden_sizes=(128, 128), dropout: float = 0.2,
                 n_classes: int = 4):
        super().__init__()
        layers, size = [], n_inputs
        for h in hidden_sizes:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        layers.append(nn.Linear(size, n_classes))       # output layer: one score per class
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
