"""A multilayer perceptron on raw pixels.

TASK 2. Build `MLP`: a fully connected network that maps one flattened,
standardised photograph (`in_dim` grey levels) to one number in [0, 1].

* `hidden` is a list of layer widths from the config, for example [256, 64];
  build one Linear + nonlinearity + Dropout block per entry.
* `dropout` is the probability from the config. Where it goes, and whether
  it belongs after the last hidden layer, is your call.
* The output must lie in [0, 1]. `prior` is the mean target of the training
  rows; it is passed to you for a reason you have to find yourself.
* `forward` returns shape (batch,), not (batch, 1).

It trains in seconds on a CPU. That is the point of starting here: every
decision in it can be tested in the time it takes to read this docstring.
Count its parameters against the number of training photographs before you
decide how much dropout it needs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: list[int], dropout: float = 0.3, prior: float = 0.5):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for width in hidden:
            layers.append(nn.Linear(prev, width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)

        # `prior` is the mean target of the training rows. A fresh network with
        # small random weights outputs roughly sigmoid(bias); initialise the
        # head bias to the logit of the prior so the first epoch starts from
        # the best constant prediction instead of 0.5, which both speeds
        # convergence and stabilises the early RMSE.
        prior = min(max(prior, 1e-6), 1 - 1e-6)
        logit = float(np.log(prior / (1.0 - prior)))
        with torch.no_grad():
            self.head.bias.fill_(logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.body(x)
        x = self.head(x)                 # (batch, 1)
        x = torch.sigmoid(x)             # map to [0, 1]
        return x.squeeze(-1)             # (batch,)
