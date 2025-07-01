import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from DiastereomericResolutions.main.solvent_reps import (
    _get_cosmo_reps,
    _get_solvent_weight,
    calculate_solvent_system_representations,
)


class TestSolventRepresentation(unittest.TestCase):
    def setUp(self):
        self.mock_cosmo_descriptors = pd.DataFrame(
            {
                "SMILES": ["CCO", "O"],
                "representation": [[0.1, 0.2], [0.3, 0.4]],
            }
        )
        self.mock_density = pd.DataFrame(
            {
                "name": ["ethanol", "water"],
                "smiles": ["CCO", "O"],
                "density/gcm3": [0.5, 1.0],
            }
        )
        self.cosmo_patch = patch.dict(
            "DiastereomericResolutions.main.solvent_reps.__dict__",
            {"COSMO_LIB": self.mock_cosmo_descriptors},
        )
        self.density_patch = patch.dict(
            "DiastereomericResolutions.main.solvent_reps.__dict__",
            {"DENSITY_LIB": self.mock_density},
        )
        self.cosmo_patch.start()  # Start the patch
        self.density_patch.start()  # Start the patch

    def tearDown(self):
        self.cosmo_patch.stop()  # Stop the patch in tearDown
        self.density_patch.stop()  # Stop the patch in tearDown

    def test_get_cosmo_reps(self):
        solvent_smiles = ["CCO", "O", "CCC"]  # CCC is not in cosmo_descriptors
        expected_reps = {
            "CCO": np.array([0.1, 0.2], dtype="float"),
            "O": np.array([0.3, 0.4], dtype="float"),
            "CCC": np.array([0.0, 0.0], dtype="float"),
        }
        actual_reps = _get_cosmo_reps(solvent_smiles)
        self.assertTrue(isinstance(actual_reps, dict))
        for smiles, expected_rep in expected_reps.items():
            self.assertIn(smiles, actual_reps)
            rep = actual_reps[smiles]
            assert isinstance(rep, np.ndarray)
            np.testing.assert_array_equal(rep, expected_rep)

    def test_get_solvent_weight(self):
        mols_dict = {
            "CCO": Chem.MolFromSmiles("CCO"),
            "O": Chem.MolFromSmiles("O"),
        }
        solv1, solv2 = "CCO", "O"
        frac1 = 0.5
        weight1, weight2 = _get_solvent_weight(solv1, solv2, frac1, None, mols_dict)
        self.assertAlmostEqual(weight1 + weight2, 1.0)
        molarity1 = frac1 * 0.5 / Descriptors.ExactMolWt(mols_dict[solv1])  # type: ignore
        molarity2 = 0.5 * 1.0 / Descriptors.ExactMolWt(mols_dict[solv2])  # type: ignore
        self.assertAlmostEqual(weight1, molarity1 / (molarity1 + molarity2))
        self.assertAlmostEqual(weight2, molarity2 / (molarity1 + molarity2))

        frac1 = 0.3
        frac2 = 0.7
        weight1, weight2 = _get_solvent_weight(solv1, solv2, frac1, frac2, mols_dict)
        molarity1 = 0.3 * 0.5 / Descriptors.ExactMolWt(mols_dict[solv1])  # type: ignore
        molarity2 = 0.7 * 1.0 / Descriptors.ExactMolWt(mols_dict[solv2])  # type: ignore
        self.assertAlmostEqual(weight1 + weight2, 1.0)
        self.assertAlmostEqual(weight1, molarity1 / (molarity1 + molarity2))
        self.assertAlmostEqual(weight2, molarity2 / (molarity1 + molarity2))

        frac1 = 1.0
        weight1, weight2 = _get_solvent_weight(solv1, solv2, frac1, None, mols_dict)
        self.assertAlmostEqual(weight1, 1.0)
        self.assertAlmostEqual(weight2, 0.0)

    def test_calculate_solvent_system_representations(
        self,
    ):
        solvent1_smiles = ["CCO", "CCO", "CCO", "CCC"]
        solvent2_smiles = ["O", "O", "O", ""]
        solvent1_frac = [1.0, 0.0, 0.5, 1.0]
        solvent2_frac = [0.0, 1.0, 0.5, 0.0]

        mols_dict = {
            "CCO": Chem.MolFromSmiles("CCO"),
            "O": Chem.MolFromSmiles("O"),
        }
        w1, w2 = _get_solvent_weight("CCO", "O", 0.5, 0.5, mols_dict)

        expected_reps = np.array(
            [
                np.array([0.1, 0.2]),
                np.array([0.3, 0.4]),
                w1 * np.array([0.1, 0.2]) + w2 * np.array([0.3, 0.4]),
                np.nan * np.array([0.1, 0.2]),
            ]
        )
        with self.assertLogs(level="WARNING"):
            actual_reps = calculate_solvent_system_representations(
                solvent1_smiles, solvent2_smiles, solvent1_frac, solvent2_frac
            )

        np.testing.assert_array_almost_equal(actual_reps, expected_reps)


if __name__ == "__main__":
    unittest.main()
