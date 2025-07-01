import logging
from collections import OrderedDict

import torch
import torch.nn as nn

from . import network_helpfuns


class SeparationNetworkRegressor(nn.Module):
    """
    A network for predicting the enantiomeric enrichment and mass fraction for
    classical salt resolution reactions
    """

    def __init__(
        self,
        enantiomer_in_dims: int,
        solvent_in_dims: int,
        use_robust_loss=False,
        context_network_hidden_dims: int = 2000,
        context_network_depth: int = 2,
        transformer_heads: int = 1,
        num_transformer_layers: int = 3,
        # controls size of aggregated rep and output of context and key networks
        attention_out_width: int = 2000,
        attention_heads: int = 10,
        regressor_network_hidden_dims: int = 2000,
        regressor_network_depth: int = 2,
        dropout_prob=None,
        activation=nn.ReLU(),
    ):
        super().__init__()

        self.use_robust_loss = use_robust_loss

        # A context network generates a context for the attention module
        # the context is created from the solvent representation
        self.context_network = network_helpfuns.SkipNetwork(
            in_dims=solvent_in_dims,
            hidden_dims=context_network_hidden_dims,
            out_dims=attention_out_width,
            n_layers=context_network_depth,
            dropout_prob=dropout_prob,
            activation=activation,
        )

        # An attention module aggregates the atomistic representations
        # generated from MD trajectories
        transformer_layer_parameters = {
            "d_model": enantiomer_in_dims,
            "nhead": transformer_heads,
            "dropout": dropout_prob if dropout_prob is not None else 0,
            "batch_first": True,
        }
        transformer_layer = nn.TransformerEncoderLayer(**transformer_layer_parameters)
        self.difference_transformer = nn.TransformerEncoder(
            transformer_layer, num_layers=num_transformer_layers
        )
        self.mean_transformer = nn.TransformerEncoder(
            transformer_layer, num_layers=num_transformer_layers
        )
        self.atom_attention = torch.nn.MultiheadAttention(
            attention_out_width,
            attention_heads,
            kdim=enantiomer_in_dims,
            vdim=enantiomer_in_dims,
            batch_first=True,
        )
        # The final part of the network takes the computed
        # representations and outputs the ee and mass frac
        out_dims = 4 if self.use_robust_loss else 2
        self.regressor = network_helpfuns.SkipNetwork(
            in_dims=3 * attention_out_width,
            hidden_dims=regressor_network_hidden_dims,
            out_dims=out_dims,
            n_layers=regressor_network_depth,
            dropout_prob=dropout_prob,
            activation=activation,
        )

        # Need batchnorms for taking the sum and difference of the two mirror image reps
        # otherwise the scale is between the two is too different and one tends to dominate
        self.bn_solv = nn.BatchNorm1d(solvent_in_dims)
        self.bn_sum = nn.BatchNorm1d(attention_out_width)
        self.bn_diff = nn.BatchNorm1d(attention_out_width)

        self.sigmoid = nn.Sigmoid()

    def aggregate_compound(
        self,
        values: torch.Tensor,
        query: torch.Tensor,
        mask: torch.Tensor,
        transformer_encoder: nn.TransformerEncoder,
    ):
        transformed_values = transformer_encoder(values, src_key_padding_mask=mask)
        query_fixed_shape = torch.unsqueeze(query, 1)
        attn_output, *_ = self.atom_attention(
            query_fixed_shape,
            transformed_values,
            transformed_values,
            key_padding_mask=mask,
        )
        # Attn output has the shape Batch, 1, Embedding size
        # We squeeze the middle dimension since it is unneccessary for our purposes
        out = torch.squeeze(attn_output, dim=1)
        return out

    def forward(self, enantiomer1, enantiomer2, solvent, mask):
        args = enantiomer1, enantiomer2, solvent, mask
        output = self.train_forward(*args)
        if self.use_robust_loss:
            assert output.shape[1] == 4
            mfrac_pred, ee_pred, _, _ = output.chunk(4, dim=1)
        else:
            assert output.shape[1] == 2
            mfrac_pred, ee_pred = output.chunk(4, dim=1)
        return mfrac_pred, ee_pred

    def train_forward(self, enantiomer1, enantiomer2, solvent, mask) -> torch.Tensor:

        # Take the absolute difference between the compressed enantiomer reps
        difference_tensor = torch.abs(enantiomer1 - enantiomer2)
        sum_tensor = (enantiomer1 + enantiomer2) / 2

        # Create the context vectors for aggregation from the solvents
        solvent_normed = self.bn_solv(solvent)
        solvent_context = self.context_network(solvent_normed)

        # Aggregate the difference tensor using the contexts created from the solvents
        aggregated_diff = self.aggregate_compound(
            difference_tensor, solvent_context, mask, self.difference_transformer
        )
        normed_diff = self.bn_diff(aggregated_diff)

        aggregated_sum = self.aggregate_compound(
            sum_tensor, solvent_context, mask, self.mean_transformer
        )
        normed_sum = self.bn_sum(aggregated_sum)

        # Concatenate the aggregated rep with the solvent and pass through a regressor FNN
        x = torch.cat([normed_diff, normed_sum, solvent_context], dim=1)
        output = self.regressor(x)

        if self.use_robust_loss:
            mfrac_ee_preds, log_std_preds = output.chunk(2, dim=1)
            mfrac_ee_preds = self.sigmoid(mfrac_ee_preds)
            output = torch.cat([mfrac_ee_preds, log_std_preds], dim=-1)
        else:
            output = self.sigmoid(output)

        return output

    def training_step(self, *args, weight=None, y_true=None):
        if y_true is None:
            raise ValueError("Must provide true label to training step function.")
        if self.use_robust_loss:
            loss = self._calculate_robust_loss(*args, y_true=y_true)
        else:
            loss = self._calculate_loss(*args, y_true=y_true)

        if weight is not None:
            weight = weight.view(loss.shape)
            loss = self._apply_weight(loss, weight)

        mean_loss = loss.mean()
        return mean_loss

    def transfer_from_pretrained(self, pretrained_state_dict: OrderedDict) -> list:
        logging.info("Transferring weights from pretrained model")
        logging.info(f"Pretrained model keys: {pretrained_state_dict.keys()}")
        logging.info(f"Current model keys: {self.state_dict().keys()}")
        assert set(self.state_dict().keys()) == set(pretrained_state_dict.keys())
        model_dict = self.state_dict()
        del (
            pretrained_state_dict["regressor.endNetwork.weight"],
            pretrained_state_dict["regressor.endNetwork.bias"],
        )
        updated_dict = {}
        skipped_keys = []
        for key in model_dict:
            if key in pretrained_state_dict:
                updated_dict[key] = pretrained_state_dict[key]
            else:
                skipped_keys.append(key)
        model_dict.update(updated_dict)
        self.load_state_dict(model_dict)
        return skipped_keys


    def _calculate_robust_loss(self, *args, y_true: torch.Tensor):
        model_output = self.train_forward(*args)
        assert model_output.shape[1] == 4
        mfrac_pred, ee_pred, mfrac_log_std, ee_log_std = model_output.chunk(4, dim=1)
        mfrac_true, ee_true = y_true.chunk(2, dim=1)
        assert mfrac_pred.shape == mfrac_true.shape and ee_pred.shape == ee_true.shape
        mfrac_loss = network_helpfuns.RobustL1Loss(
            mfrac_pred, mfrac_log_std, mfrac_true
        )
        ee_loss = network_helpfuns.RobustL1Loss(ee_pred, ee_log_std, ee_true)
        total_loss = mfrac_loss + ee_loss
        return total_loss

    def _calculate_loss(self, *args, y_true: torch.Tensor):
        model_output = self.train_forward(*args)
        assert model_output.shape[1] == 2
        mfrac_pred, ee_pred = model_output.chunk(2, dim=1)
        mfrac_true, ee_true = y_true.chunk(2, dim=1)
        assert mfrac_pred.shape == mfrac_true.shape and ee_pred.shape == ee_true.shape
        criterion = nn.L1Loss(reduction="none")
        total_loss = criterion(mfrac_pred, mfrac_true) + criterion(ee_pred, ee_true)
        return total_loss

    def _apply_weight(self, loss, weight):
        assert loss.shape == weight.shape
        weighed_loss = loss * weight
        return weighed_loss


class SeparationNetworkClassifier(SeparationNetworkRegressor):
    def __init__(self, **model_params):
        super().__init__(**model_params)
        hidden_dims = self.regressor.endNetwork.in_features
        self.regressor.endNetwork = nn.Linear(hidden_dims, 1)
        self.use_robust_loss = False

    def forward(self, enantiomer1, enantiomer2, solvent, mask):
        args = enantiomer1, enantiomer2, solvent, mask
        output = self.train_forward(*args)
        return output

    def training_step(self, *args, weight=None, y_true=None):
        if y_true is None:
            raise ValueError("Must provide true label to training step function.")
        y_pred = self.forward(*args)
        y_true = y_true.view(y_pred.shape)
        assert y_true.shape == y_pred.shape
        # Define loss function
        if weight is None:
            criterion = nn.BCELoss(reduction="mean")
        else:
            weight = weight.view(y_pred.shape)
            criterion = nn.BCELoss(weight=weight, reduction="mean")
        loss = criterion(y_pred, y_true)
        return loss
