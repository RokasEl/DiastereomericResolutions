from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from DiastereomericResolutions.main.data_loading import reps_to_torch
from DiastereomericResolutions.main.network import (
    SeparationNetworkClassifier,
    SeparationNetworkRegressor,
)
from DiastereomericResolutions.main.reaction_representation import ReactionRep
from DiastereomericResolutions.main.training import many_tensor_to_device
from DiastereomericResolutions.Representation.molecular_representation import (
    MolecularRepresentation,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def dummy_molecular_rep(n_heavy=2):
    manybody_rep = np.ones((n_heavy, 3, 2))
    onebody_rep = np.ones((n_heavy, 2))
    return MolecularRepresentation(
        manybody_rep=manybody_rep,
        onebody_rep=onebody_rep,
        N_channels=3,
        N_onebody_channels=2,
        N_heavy_ats=n_heavy,
        heavy_atom_indices=np.arange(n_heavy),
        mask=None,
    )


def _many_tensors_to_dtype(tensors, dtype):
    return [tensor.to(dtype) for tensor in tensors]


class TestSeparationNetworks(TestCase):
    def setUp(self) -> None:
        rep1 = ReactionRep(
            name="dummy",
            reactant_sep_rep=dummy_molecular_rep(2),
            reactant_sep_mirrored_rep=dummy_molecular_rep(2),
            solvent_rep=np.random.randn(7),
        )
        rep2 = ReactionRep(
            name="dummy",
            reactant_sep_rep=dummy_molecular_rep(3),
            reactant_sep_mirrored_rep=dummy_molecular_rep(3),
            solvent_rep=np.random.randn(7),
        )
        rep1.pad(3)
        rep2.pad(3)
        self.dataset = reps_to_torch([rep1, rep2])

        self.model_params = {
            "enantiomer_in_dims": 8,
            "transformer_heads": 2,
            "solvent_in_dims": 7,
            # make the hiddens dims coprime, to check no hidden
            # codependencies
            "context_network_hidden_dims": 11,
            "context_network_depth": 1,
            "attention_out_width": 9,
            "attention_heads": 3,
            "regressor_network_hidden_dims": 13,
            "regressor_network_depth": 1,
        }

    def testForwardPass(self):
        model = SeparationNetworkRegressor(**self.model_params)
        model.to(torch.float32).to(DEVICE)
        repR, repS, repSolv, mask = _many_tensors_to_dtype(
            many_tensor_to_device(*self.dataset, device=DEVICE), torch.float32
        )

        output = model(repR, repS, repSolv, mask)
        self.assertEqual(output[0].shape, output[1].shape)
        self.assertEqual(len(output), 2)

        self.model_params["use_robust_loss"] = True
        model = SeparationNetworkRegressor(**self.model_params)
        model.to(torch.float32).to(DEVICE)

        output = model(repR, repS, repSolv, mask)
        self.assertEqual(len(output), 2)

    def testTrainForwardPass(self):
        model = SeparationNetworkRegressor(**self.model_params)
        model.to(DEVICE)
        repR, repS, repSolv, mask = _many_tensors_to_dtype(
            many_tensor_to_device(*self.dataset, device=DEVICE), torch.float32
        )

        output = model.train_forward(repR, repS, repSolv, mask)
        self.assertEqual(output.shape, (2, 2))

        self.model_params["use_robust_loss"] = True
        model = SeparationNetworkRegressor(**self.model_params)
        model.to(DEVICE)

        output = model.train_forward(repR, repS, repSolv, mask)
        self.assertEqual(output.shape, (2, 4))

    def testFirstTwoOutputsBetweenZeroAndOneAndLastTwoUnlimited(self):
        self.model_params["use_robust_loss"] = True
        model = SeparationNetworkRegressor(**self.model_params)
        for p in model.parameters():
            p.data.fill_(1)
        model.to(DEVICE)

        repR, repS, repSolv, mask = _many_tensors_to_dtype(
            many_tensor_to_device(*self.dataset, device=DEVICE), torch.float32
        )
        output = model.train_forward(repR, repS, repSolv, mask)

        valuePreds, logStdPreds = output.chunk(2, dim=1)

        assert torch.all(valuePreds <= 1) and torch.all(valuePreds >= 0)
        assert torch.all(logStdPreds >= 1)

        model = SeparationNetworkRegressor(**self.model_params)
        for p in model.parameters():
            p.data.fill_(-1)
        model.to(DEVICE)

        repR, repS, repSolv, mask = _many_tensors_to_dtype(
            many_tensor_to_device(*self.dataset, device=DEVICE), torch.float32
        )
        output = model.train_forward(repR, repS, repSolv, mask)

        valuePreds, logStdPreds = output.chunk(2, dim=1)

        assert torch.all(valuePreds <= 1) and torch.all(valuePreds >= 0)
        assert torch.all(logStdPreds <= 0)

    def testApplyWeight(self):
        model = SeparationNetworkRegressor(**self.model_params)
        with self.assertRaises(AssertionError):
            loss = torch.tensor(np.random.random((100, 1)))
            weight = torch.tensor(np.random.random(100))
            model._apply_weight(loss, weight)

        loss = torch.zeros(100)
        weight = torch.ones(100)
        out = model._apply_weight(loss, weight)
        expected_out = torch.zeros(100)
        assert torch.all(expected_out == out)

        loss = torch.ones(100, 4)
        weight = torch.ones(100, 4) * 2
        out = model._apply_weight(loss, weight)
        expected_out = torch.ones(100, 4) * 2
        assert torch.all(expected_out == out)

    def testCorrectLossCalculationIsUsed(self):
        model = SeparationNetworkRegressor(**self.model_params)
        model.to(DEVICE)
        repR, repS, repSolv, mask = _many_tensors_to_dtype(
            many_tensor_to_device(*self.dataset, device=DEVICE), torch.float32
        )
        label = torch.tensor(
            np.random.random((2, 2)), dtype=torch.float32, device=DEVICE
        )
        with patch(
            "DiastereomericResolutions.main.network.SeparationNetworkRegressor._calculate_loss"
        ) as func_mock:
            model.training_step(repR, repS, repSolv, mask, y_true=label)
            func_mock.assert_called_with(repR, repS, repSolv, mask, y_true=label)

        self.model_params["use_robust_loss"] = True
        model = SeparationNetworkRegressor(**self.model_params)
        model.to(DEVICE)

        with patch(
            "DiastereomericResolutions.main.network.SeparationNetworkRegressor._calculate_robust_loss"
        ) as func_mock:
            model.training_step(repR, repS, repSolv, mask, y_true=label)
            func_mock.assert_called_with(repR, repS, repSolv, mask, y_true=label)

    def testTransferringRegressorIntoClassifier(self):
        regressor = SeparationNetworkRegressor(**self.model_params)
        classifier = SeparationNetworkClassifier(**self.model_params)
        for reg_items, class_items in zip(
            regressor.named_parameters(), classifier.named_parameters()
        ):
            reg_name, reg_val = reg_items
            class_name, class_val = class_items
            are_parameters_equal = torch.equal(reg_val, class_val)
            self.assertEqual(class_name, reg_name)
            if "weight" in reg_name and (
                "bn" not in reg_name and "norm" not in reg_name
            ):
                self.assertFalse(are_parameters_equal)
        regressor_state_dict = regressor.state_dict()
        skipped_keys = classifier.transfer_from_pretrained(regressor_state_dict)
        self.assertEqual(
            set(skipped_keys),
            {"regressor.endNetwork.weight", "regressor.endNetwork.bias"},
        )

        for reg_items, class_items in zip(
            regressor.named_parameters(), classifier.named_parameters()
        ):
            reg_name, reg_val = reg_items
            class_name, class_val = class_items
            are_parameters_equal = torch.equal(reg_val, class_val)
            self.assertEqual(class_name, reg_name)
            if reg_name not in skipped_keys:
                self.assertTrue(are_parameters_equal)

    def testTransferringRegressorOnCuda(self):
        regressor = SeparationNetworkRegressor(**self.model_params)
        regressor.to(DEVICE)
        classifier = SeparationNetworkClassifier(**self.model_params)
        skipped_keys = classifier.transfer_from_pretrained(regressor.state_dict())
        classifier.to(DEVICE)
        self.assertEqual(
            set(skipped_keys),
            {"regressor.endNetwork.weight", "regressor.endNetwork.bias"},
        )

    def testTransferringAndSaving(self):
        regressor = SeparationNetworkRegressor(**self.model_params)
        classifier = SeparationNetworkClassifier(**self.model_params)
        classifier.transfer_from_pretrained(regressor.state_dict())
        saved_model = classifier.state_dict()
        new_classifier = SeparationNetworkClassifier(**self.model_params)
        new_classifier.load_state_dict(saved_model)

    def testTransferLearningChangesLastLayersOnly(self):
        regressor = SeparationNetworkRegressor(**self.model_params)
        regressor.to(DEVICE)
        classifier = SeparationNetworkClassifier(**self.model_params)
        classifier.to(DEVICE)
        skipped_keys = classifier.transfer_from_pretrained(regressor.state_dict())
        values_before_training = {
            k: classifier.state_dict()[k].detach().clone() for k in skipped_keys
        }

        for name, param in classifier.named_parameters():
            if name not in skipped_keys:
                param.requires_grad = False
        optimizer = torch.optim.SGD(classifier.parameters(), lr=1e-2)
        repR, repS, repSolv, mask = _many_tensors_to_dtype(
            many_tensor_to_device(*self.dataset, device=DEVICE), torch.float32
        )
        success = torch.tensor(
            np.random.random((2, 1)), dtype=torch.float32, device=DEVICE
        )
        for _ in range(10):
            loss = classifier.training_step(repR, repS, repSolv, mask, y_true=success)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        for reg_items, class_items in zip(
            regressor.named_parameters(), classifier.named_parameters()
        ):
            reg_name, reg_val = reg_items
            class_name, class_val = class_items
            are_parameters_equal = torch.equal(reg_val, class_val)
            self.assertEqual(class_name, reg_name)
            if reg_name not in skipped_keys:
                self.assertTrue(are_parameters_equal)

        values_after_training = {
            k: classifier.state_dict()[k].detach().clone() for k in skipped_keys
        }

        for k in values_after_training:
            self.assertTrue(
                not torch.equal(values_before_training[k], values_after_training[k])
            )
