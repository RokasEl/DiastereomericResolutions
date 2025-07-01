import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter


class var_norm(nn.Module):
    def __init__(self, num_features, eps=1e-3):

        super().__init__()
        self.num_features = num_features
        self.running_var = Parameter(torch.ones(num_features), requires_grad=False)
        self.num_batches_tracked = 0
        self.eps = eps

    def forward(self, inp):

        exponential_average_factor = 0.0

        mask = torch.ones_like(inp[..., 0])
        mask = mask.unsqueeze(-1)
        shape = inp.shape
        shape_mask = mask.shape

        n = mask.sum()

        mask = mask / (n + 1e-8)

        inp = inp.reshape((-1, shape[-1]))

        mask = mask.reshape((-1, 1))

        if self.training:

            self.num_batches_tracked += 1
            exvf = 1.0 / (1.0 + float(self.num_batches_tracked))
            exponential_average_factor = exvf

        var = (mask * inp**2).sum(dim=0)  # - mean ** 2

        var = torch.clamp(var, self.eps, 1e8)
        if self.training:
            with torch.no_grad():
                self.running_var.data = (
                    exponential_average_factor * var * (n / (n - 1.0))
                    + (1.0 - exponential_average_factor) * self.running_var.data
                )

        inp = (inp) / (self.running_var[None, :] ** (1.0 / 2.0))
        inp = inp.reshape(shape)
        mask = mask.reshape(shape_mask)

        return inp

class CompressionNetwork(nn.Module):
    def __init__(
        self,
        in_dims,
        bottleneck_dim=10,
        hidden_dims=1000,
    ):
        super().__init__()
        self.in_dims = in_dims
        self.bottleneck_dim = bottleneck_dim
        self.compressor = torch.nn.Sequential(
            torch.nn.Linear(in_dims, hidden_dims),
            torch.nn.LeakyReLU(0.1),
            torch.nn.Linear(hidden_dims, bottleneck_dim),
        )

    def forward(self, x):
        x = self.compressor(x)
        return x


class DecompressionNetwork(nn.Module):
    def __init__(
        self,
        in_dims,
        bottleneck_dim=10,
        hidden_dims=1000,
    ):
        super().__init__()
        self.in_dims = in_dims
        self.bottleneck_dim = bottleneck_dim
        self.decompression = torch.nn.Sequential(
            torch.nn.Linear(bottleneck_dim, hidden_dims),
            torch.nn.LeakyReLU(0.1),
            torch.nn.Linear(hidden_dims, in_dims),
        )

    def forward(self, x):
        out = self.decompression(x)
        return out


class AENetwork(nn.Module):
    def __init__(
        self,
        input_dim,
        bottleneck_dim=20,
        hidden_dims=1000,
        rep_shape=42,
        at_shape=14,
        old_version=False,
    ):
        super().__init__()

        self.compression_network = CompressionNetwork(
            input_dim,
            bottleneck_dim,
            hidden_dims=hidden_dims,
        )

        self.decompression_network = DecompressionNetwork(
            in_dims=input_dim,
            bottleneck_dim=bottleneck_dim,
            hidden_dims=hidden_dims,
        )
        if old_version:
            self.inp_bn_at = var_norm(at_shape, eps=1e-7)
        else:
            self.inp_bn_at = nn.LayerNorm(at_shape)

        self.inp_bn_rep = var_norm(rep_shape, eps=1e-7)
        self.bottleneck_bn = torch.nn.BatchNorm1d(
            bottleneck_dim, eps=1e-3, momentum=0.1, affine=False
        )

        self.rep_shape = rep_shape
        self.at_shape = at_shape
        for name, param in self.named_parameters():
            if name.split(".")[-1] == "weight" and len(param.shape) > 1:
                param = nn.init.kaiming_uniform_(
                    param, a=0.01, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.prep_x(x)
        x = self.compression_network(x)
        x = self.bottleneck_bn(x)
        return x

    def debug(self, x):
        # Return the encoding
        comp = self.forward(x)
        return self.decompression_network(comp)

    def _reshape_to_channels(self, x:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        (num_atoms, num_featurers) -> [(num_atoms, num_at_features), (num_atoms, num_rep_channels, num_bins)]
        """
        x_atomic = x[..., : self.at_shape] # (num_atoms, num_features)
        x_manybody = x[..., self.at_shape :] # (num_atoms, num_features)
        num_atoms, *_ = x_atomic.shape
        x_manybody_reshaped = x_manybody.reshape(num_atoms, self.rep_shape, -1)
        return x_atomic, x_manybody_reshaped

    def _reshape_to_flat(self, x_atomic:torch.Tensor, x_manybody:torch.Tensor) -> torch.Tensor:
        """
        [(num_atoms, num_at_features), (num_atoms, num_rep_channels, num_bins)] -> (num_atoms, num_features)
        """
        x_manybody = x_manybody.reshape(-1, self.rep_shape * x_manybody.shape[-1])
        x = torch.cat((x_atomic, x_manybody), dim=-1)
        return x

    def prep_x(self, x:torch.Tensor) -> torch.Tensor:

        x_at, x_rep = self._reshape_to_channels(x)
        x_at = self.inp_bn_at(x_at)
        x_rep = self.inp_bn_rep(x_rep.transpose(-2,-1)).transpose(-2,-1)
        return self._reshape_to_flat(x_at, x_rep)

    def training_step(self, batch, equal_channel_weight:bool=False) -> torch.Tensor:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = batch.float().to(device)

        z = self.forward(x)
        x_hat = self.decompression_network(z)

        if equal_channel_weight:
            errors = F.mse_loss(x_hat, x, reduction="none")
            error_atomic, error_manybody = self._reshape_to_channels(errors)
            variances = self.inp_bn_rep.running_var
            error_atomic = error_atomic.mean()
            error_manybody = error_manybody / variances[None, :, None]
            error_manybody = error_manybody.mean(dim=(0,-1)) # mean over atoms and bins
            loss = error_atomic + error_manybody.sum()

        else:
            loss = F.mse_loss(x_hat, x, reduction="none")
            loss = loss.mean()

        return loss
