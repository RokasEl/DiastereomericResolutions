import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from DiastereomericResolutions.main import ModelTask
from DiastereomericResolutions.main.data_loading import (
    MolecularRepresentation,
    ReactionRep,
    _load_reps,
    _node_name,
    _rep_name,
    compress_reps,
    generate_weights,
    get_valid_reps,
    reps_to_torch,
    split_data,
    split_indices,
    transform_regression_to_classification,
)


def dummy_molecular_rep(n_heavy=2):
    manybody_rep = np.ones((n_heavy, 3, 3))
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
class DummyRepresentationEngine:
    def __init__(self, name, frames):
        self.name = name
        # Simulate failure for a specific representation name.
        if name == "0003-0004-rep":
            raise FileNotFoundError
        self.representation = dummy_molecular_rep(2)

class DummyMoleculeDatabase:
    def get_molecule_id(self, mol):
        return int(mol)

def dummy_get_needed_pairs(df, mol_db):
    pairs = set()
    for _, row in df.iterrows():
        pairs.add((mol_db.get_molecule_id(row["reactant"]), mol_db.get_molecule_id(row["separator"])))
    return pairs

def dummy_calculate_solvent_system_representations(_1, _2, frac1, frac2):
    return [np.array([f1, f2]) for f1, f2 in zip(frac1, frac2)]

class DummyCompressor(torch.nn.Module):
    def forward(self, x):
        # x: (batch, num_features) -> (batch, 7)
        return x[:, :7]


class TestModuleFunctions(unittest.TestCase):
    def test_node_and_rep_name(self):
        self.assertEqual(_node_name((1, 2), False), "0001-0002")
        self.assertEqual(_node_name((1, 2), True), "0001-0002-mirrored")
        self.assertEqual(_rep_name((1, 2), False), "0001-0002-rep")
        self.assertEqual(_rep_name((1, 2), True), "0001-0002-mirrored-rep")

    @patch("DiastereomericResolutions.main.data_loading.RepresentationEngine", new=DummyRepresentationEngine)
    def test_load_reps(self):
        pair_ids = {(1, 2), (3, 4)}
        with self.assertLogs(level="WARNING"):
            rep_lib = _load_reps(pair_ids)
        self.assertIn("0001-0002", rep_lib)
        self.assertIn("0003-0004", rep_lib)
        rep, rep_mirr = rep_lib["0001-0002"]
        self.assertIsNotNone(rep)
        self.assertIsNotNone(rep_mirr)
        rep_fail, rep_mirr_fail = rep_lib["0003-0004"]
        self.assertIsNone(rep_fail)
        self.assertIsNone(rep_mirr_fail)

    @patch("DiastereomericResolutions.main.data_loading.RepresentationEngine", new=DummyRepresentationEngine)
    @patch("DiastereomericResolutions.main.data_loading.calculate_solvent_system_representations", new=dummy_calculate_solvent_system_representations)
    @patch("DiastereomericResolutions.main.data_loading._get_needed_pairs", new=dummy_get_needed_pairs)
    def test_get_valid_reps(self):
        df = pd.DataFrame({
            "reactant": [1, 3],
            "separator": [2, 4],
            "solvent_1": ["A", "C"],
            "solvent_2": ["B", "D"],
            "solvent_1_frac": [0.3, 0.5],
            "solvent_2_frac": [0.7, 0.5],
        })
        mol_db = DummyMoleculeDatabase()
        with self.assertLogs(level="WARNING"):
            df_valid, valid_reps = get_valid_reps(df, mol_db) # type: ignore
        # Only the first row (pair (1,2)) should be valid.
        self.assertEqual(len(df_valid), 1)
        self.assertEqual(len(valid_reps), 1)
        valid, _ = valid_reps[0].validate()
        self.assertTrue(valid)

    def test_reps_to_torch(self):
        rep1 = ReactionRep(
            name="dummy",
            reactant_sep_rep=dummy_molecular_rep(2),
            reactant_sep_mirrored_rep=dummy_molecular_rep(2),
            solvent_rep=np.array([0.3, 0.7]),
        )
        rep2 = ReactionRep(
            name="dummy2",
            reactant_sep_rep=dummy_molecular_rep(2),
            reactant_sep_mirrored_rep=dummy_molecular_rep(2),
            solvent_rep=np.array([0.5, 0.5]),
        )
        rep1.pad(2)
        rep2.pad(2)
        pair_rep, pair_rep_mirr, solvent_rep, mask = reps_to_torch([rep1, rep2])
        feature_dim = rep1.reactant_sep_rep.full_rep.shape[1] # type: ignore
        self.assertEqual(pair_rep.shape, (2, 2, feature_dim))
        self.assertEqual(pair_rep_mirr.shape, (2, 2, feature_dim))
        self.assertEqual(mask.shape, (2, 2))
        self.assertEqual(solvent_rep.shape, (2, 2))

    def test_compress_reps(self):
        n_molecules, max_atoms, num_features = 4, 5, 10
        # Create a sequential tensor to track boundaries clearly.
        uncompressed = torch.arange(n_molecules * max_atoms * num_features, dtype=torch.float32)
        uncompressed = uncompressed.reshape(n_molecules, max_atoms, num_features)
        compressor = DummyCompressor()
        device = "cpu"
        compressed = compress_reps(uncompressed, compressor, device)
        self.assertEqual(compressed.shape, (n_molecules, max_atoms, 7))
        self.assertFalse(torch.isnan(compressed).any())
        # Verify boundaries: each molecule's atoms are compressed correctly.
        for i in range(n_molecules):
            for j in range(max_atoms):
                expected = uncompressed[i, j, :7]
                np.testing.assert_allclose(compressed[i, j].numpy(), expected.numpy())

class TestUtilFunctions(unittest.TestCase):
    def testReweightDataClassification(self):
        true_classes = np.ones(100)
        np.testing.assert_array_equal(
            np.ones(100), generate_weights(true_classes, task=ModelTask.CLASSIFICATION)
        )

        true_classes = np.concatenate([np.ones(50), np.zeros(50)])
        expected_out = np.ones(100) * 2
        np.testing.assert_array_equal(
            expected_out, generate_weights(true_classes, task=ModelTask.CLASSIFICATION)
        )

        true_classes = np.concatenate([np.ones(90), np.zeros(10)])
        expected_out = np.concatenate([np.ones(90) * 100 / 90, np.ones(10) * 10])
        np.testing.assert_array_equal(
            expected_out, generate_weights(true_classes, task=ModelTask.CLASSIFICATION)
        )

        true_classes = np.concatenate([np.ones(80), np.zeros(10), np.ones(10) * 2])
        expected_out = np.concatenate(
            [np.ones(80) * 100 / 80, np.ones(10) * 10, np.ones(10) * 10]
        )
        np.testing.assert_array_equal(
            expected_out, generate_weights(true_classes, task=ModelTask.CLASSIFICATION)
        )

    def testReweightDataRegression(self):
        regression_values = np.random.rand(1000).reshape(-1, 1)
        num_low_uniform = np.sum(
            np.ones_like(regression_values)[regression_values < 0.33]
        )
        num_medium_uniform = (
            np.sum(np.ones_like(regression_values)[regression_values < 0.66])
            - num_low_uniform
        )
        num_high_uniform = len(regression_values) - num_medium_uniform - num_low_uniform
        inverse_prob_low_uniform = len(regression_values) / num_low_uniform
        inverse_prob_medium_uniform = len(regression_values) / num_medium_uniform
        inverse_prob_high_uniform = len(regression_values) / num_high_uniform
        expected_out = np.ones_like(regression_values)
        expected_out[:] = inverse_prob_high_uniform
        expected_out[regression_values < 0.66] = inverse_prob_medium_uniform
        expected_out[regression_values < 0.33] = inverse_prob_low_uniform
        expected_out = expected_out.flatten()
        np.testing.assert_array_almost_equal(
            expected_out, generate_weights(regression_values, task=ModelTask.REGRESSION)
        )

        regression_values = np.random.exponential(scale=5, size=(1000))
        regression_values /= regression_values.max()
        num_low_exponential = np.sum(
            np.ones_like(regression_values)[regression_values < 0.33]
        )
        num_medium_exponential = (
            np.sum(np.ones_like(regression_values)[regression_values < 0.66])
            - num_low_exponential
        )
        num_high_exponential = (
            len(regression_values) - num_medium_exponential - num_low_exponential
        )
        inverse_prob_low_exponential = len(regression_values) / num_low_exponential
        inverse_prob_medium_exponential = (
            len(regression_values) / num_medium_exponential
        )
        inverse_prob_high_exponential = len(regression_values) / num_high_exponential
        expected_out = np.ones_like(regression_values)
        expected_out[:] = inverse_prob_high_exponential
        expected_out[regression_values < 0.66] = inverse_prob_medium_exponential
        expected_out[regression_values < 0.33] = inverse_prob_low_exponential
        np.testing.assert_array_almost_equal(
            expected_out, generate_weights(regression_values, task=ModelTask.REGRESSION)
        )

        self.assertGreater(inverse_prob_high_exponential, inverse_prob_high_uniform)
        self.assertGreater(inverse_prob_low_uniform, inverse_prob_low_exponential)
        self.assertGreater(
            inverse_prob_high_exponential, inverse_prob_medium_exponential
        )
        self.assertGreater(
            inverse_prob_medium_exponential, inverse_prob_low_exponential
        )

    def testTransformRegressionValuesIntoTwoGroups(self):
        regression_values = np.random.rand(10000)
        expected_out = np.ones_like(regression_values) * 2
        expected_out[regression_values < 0.66] = 1
        expected_out[regression_values < 0.33] = 0
        classification_values = transform_regression_to_classification(
            regression_values
        )
        np.testing.assert_array_equal(classification_values, expected_out)

    def testSplitDataReturnsCorrectFractions(self):
        data = {"A": np.arange(99), "B": np.arange(99)}
        df = pd.DataFrame(data)

        fractions = np.linspace(0, 1, num=10)
        for frac in fractions:
            _, val_df = split_data(df, frac)
            self.assertAlmostEqual(round(len(val_df) / len(df), 1), round(frac, 1))

    def testSplitDataStratifiesCorrectly(self):
        data = {"A": np.arange(100), "B": np.arange(100)}
        data["C"] = np.concatenate([np.ones(60), np.zeros(40)])  # type: ignore
        df = pd.DataFrame(data)

        train_df, test_df = split_data(df, 0.2, stratification_column="C")
        self.assertEqual(train_df["C"].values.sum(), 100 * 0.8 * 0.6) # type: ignore
        self.assertEqual(test_df["C"].values.sum(), 100 * 0.2 * 0.6) # type: ignore

        data["C"] = np.concatenate([np.ones(10), np.zeros(40), np.ones(50) * 2])  # type: ignore
        df = pd.DataFrame(data)

class TestSplitIndices(unittest.TestCase):
    def test_split_indices_returns_correct_fractions(self):
        total_samples = 99
        fractions = np.linspace(0, 1, num=10)
        for frac in fractions:
            train_idx, val_idx = split_indices(
                stratification=None, validation_frac=frac, total_samples=total_samples
            )
            self.assertAlmostEqual(len(val_idx) / total_samples, frac, places=1)

    def test_split_indices_stratifies_correctly(self):
        # First test: binary stratification
        strat = np.concatenate([np.ones(60), np.zeros(40)])
        train_idx, val_idx = split_indices(strat, validation_frac=0.2)
        self.assertEqual(len(train_idx), 80)
        self.assertEqual(len(val_idx), 20)
        self.assertEqual(np.sum(strat[val_idx] == 1), 12)
        self.assertEqual(np.sum(strat[val_idx] == 0), 8)

        # Second test: multiple groups
        strat = np.concatenate([np.ones(10), np.zeros(40), np.ones(50) * 2])
        train_idx, val_idx = split_indices(strat, validation_frac=0.2)
        expected_counts = {1: int(10 * 0.2), 0: int(40 * 0.2), 2: int(50 * 0.2)}
        for group, expected in expected_counts.items():
            self.assertEqual(np.sum(strat[val_idx] == group), expected)



if __name__ == "__main__":
    unittest.main()
