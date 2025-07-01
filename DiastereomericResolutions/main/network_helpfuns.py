import logging

import numpy as np
import torch
import torch.nn as nn


class SkipNetwork(nn.Module):
    """
    Implements a Skip network which starts with takes
    a tensor of shape N x in_dims as input and outputs N x out_dims as output
    Inbetween the input and the output is a fully connected network with added skip connections
    of width hidden_dims and depth n_layers
    The difference from the Skip_Block below is that SkipNetwork does not use batchnorms
    """

    def __init__(
        self,
        in_dims=3,
        hidden_dims=3,
        out_dims=3,
        n_layers=3,
        dropout_prob=None,
        activation=torch.nn.ReLU(),
    ):
        super().__init__()

        self.n_layers = n_layers  # needed in the forward

        if dropout_prob is None:
            self.use_dropout = False
        else:
            self.use_dropout = True
            self.dropout = torch.nn.Dropout(p=dropout_prob)

        # Starting transformation to transform input to N X hidden_dims
        self.startingNetwork = torch.nn.Linear(in_dims, hidden_dims)
        # Create the skip layers
        layers_in = []
        # layers_out = []
        for _ in range(n_layers):
            layers_in.append(torch.nn.Linear(hidden_dims, hidden_dims))
            # layers_out.append(torch.nn.Linear(hidden_dims, hidden_dims))
        self.skipLayers_in = torch.nn.ModuleList(layers_in)
        # self.skipLayers_out = torch.nn.ModuleList(layers_out)
        if n_layers == 0:
            logging.warning(
                "A SkipNetwork with n_layers = 0 corresponds to a two layer FNN."
            )
        # Out layer
        self.endNetwork = torch.nn.Linear(hidden_dims, out_dims)

        # One activation is used throughout the whole network
        self.activation = activation

    def forward(self, x):
        x = self.startingNetwork(x)
        x = self.activation(x)
        if self.use_dropout:
            x = self.dropout(x)

        for i in range(self.n_layers):
            x_previous = x
            x_new = self.skipLayers_in[i](x)
            x_new = self.activation(x_new)
            # x_new = self.skipLayers_out[i](x_new)
            if self.use_dropout:
                x_new = self.dropout(x_new)
            x = x_previous + x_new

        x = self.endNetwork(x)
        return x


# The Robust Loss functions are taken from https://github.com/CompRhys/aviary/
def RobustL1Loss(output, log_std, target):
    """
    Robust L1 loss using a lorentzian prior. Allows for estimation
    of an aleatoric uncertainty.
    """
    loss = np.sqrt(2.0) * torch.abs(output - target) * torch.exp(-log_std) + log_std
    return loss


def RobustL2Loss(output, log_std, target):
    """
    Robust L2 loss using a gaussian prior. Allows for estimation
    of an aleatoric uncertainty.
    """
    # NOTE can we scale log_std by something sensible to improve the OOD behaviour?
    loss = 0.5 * torch.pow(output - target, 2.0) * torch.exp(-2.0 * log_std) + log_std
    return loss
