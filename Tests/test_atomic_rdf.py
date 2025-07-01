import unittest

import numpy as np
import numpy.testing as npt

from DiastereomericResolutions.Representation.legacy_implementation import (
    gen_weighted_rdf,
)
from DiastereomericResolutions.Representation.weighted_rdf import (
    gen_weighted_rdf as gen_weighted_rdf_refactored,
)


class TestRDFFunctions(unittest.TestCase):
    def setUp(self):
        # Example input data for testing
        self.num_atoms = 5
        self.nbins = 10
        np.random.seed(42)  # for reproducible tests

        positions = np.random.rand(self.num_atoms, 3) * 10
        self.distance_matrix = np.linalg.norm(
            positions[:, None] - positions[None], axis=-1
        )
        self.num_atomic_properties = 7
        self.num_bond_properties = 17
        self.at_props = np.random.rand(
            self.num_atoms, self.num_atomic_properties
        )  # Example atom properties
        self.bond_props = np.random.rand(
            self.num_atoms, self.num_atoms, self.num_bond_properties
        )

        self.all_atoms_distances = positions[np.newaxis] - positions[:, np.newaxis]

    def test_gen_weighted_rdf_single_atom(self):
        """Test original function for a single atom index"""
        specific_idx = 2  # Test for the 3rd atom
        original_out, original_at_props = gen_weighted_rdf(
            self.distance_matrix.copy(),
            self.at_props.copy(),
            self.bond_props.copy(),
            self.all_atoms_distances.copy(),
            specific_idx=specific_idx,
            nbins=self.nbins,
        )

        # We are mainly checking if it runs without errors and returns something
        self.assertIsInstance(original_out, np.ndarray)
        self.assertIsInstance(original_at_props, np.ndarray)
        self.assertTrue(
            original_out.shape == (self.num_bond_properties * 3, self.nbins)
        )
        # Check output shape
        self.assertEqual(
            original_at_props.shape, (self.num_atomic_properties,)
        )  # Check at_props shape

    def test_gen_weighted_rdf_refactored_vs_original(self):
        """Test refactored function against original for all atoms, comparing each atom's result"""
        refactored_outputs = gen_weighted_rdf_refactored(
            self.distance_matrix.copy(), self.bond_props.copy(), nbins=self.nbins
        )

        # Check if refactored function returns outputs for all atoms
        self.assertIsInstance(refactored_outputs, np.ndarray)
        self.assertEqual(
            refactored_outputs.shape[0], self.num_atoms
        )  # Check output shape for all atoms

        for i in range(self.num_atoms):
            original_out, original_at_props = gen_weighted_rdf(
                self.distance_matrix.copy(),
                self.at_props,
                self.bond_props.copy(),
                self.all_atoms_distances.copy(),
                specific_idx=i,
                nbins=self.nbins,
            )
            refactored_out_atom_i = refactored_outputs[i]
            refactored_at_props_atom_i = self.at_props[i]

            # Compare the outputs for each atom - using np.allclose for numerical comparison
            npt.assert_allclose(original_out, refactored_out_atom_i)
            npt.assert_allclose(original_at_props, refactored_at_props_atom_i)

    def test_gen_weighted_rdf_refactored_vs_original_four_body(self):
        """Test refactored function against original with four_body_term=True"""

        self.assertRaises(
            NotImplementedError,
            gen_weighted_rdf_refactored,
            self.distance_matrix,
            self.bond_props,
            nbins=self.nbins,
            four_body_term=True,
        )
