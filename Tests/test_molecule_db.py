import unittest

from DiastereomericResolutions.Helper_funs.utils import canonicalize_smiles, get_alias
from DiastereomericResolutions.main.molecule_db import MoleculeDatabase


class TestMoleculeDatabase(unittest.TestCase):
    def setUp(self) -> None:
        # Use an in-memory database for testing
        self.db = MoleculeDatabase(db_filename=":memory:")

    def tearDown(self) -> None:
        self.db.close_connection()

    def test_duplicate_molecule(self):
        """Test that inserting the same molecule twice returns the same ID."""
        smi = "C[C@H](O)Cl"
        id1 = self.db.get_molecule_id(smi)
        id2 = self.db.get_molecule_id(smi)
        self.assertEqual(id1, id2)

    def test_enantiomer_mapping(self):
        """Test that enantiomers map to the same ID."""
        smi1 = "C[C@H](O)Cl"
        # Create an enantiomer by flipping chirality markers using get_alias.
        smi2 = get_alias(canonicalize_smiles(smi1))
        id1 = self.db.get_molecule_id(smi1)
        id2 = self.db.get_molecule_id(smi2)
        self.assertEqual(id1, id2)

    def test_get_smiles_by_id(self):
        """Test retrieving a canonical SMILES via molecule ID and __getitem__."""
        smi = "C[C@H](O)Cl"
        molecule_id = self.db.get_molecule_id(smi)
        canonical = canonicalize_smiles(smi)
        alias = get_alias(canonical)
        result = self.db.get_smiles_by_id(molecule_id)
        self.assertIn(result, (canonical, alias))
        self.assertIn(self.db[molecule_id], (canonical, alias))

    def test_invalid_id(self):
        """Test that retrieving a SMILES for a non-existent ID raises IndexError."""
        with self.assertRaises(IndexError):
            _ = self.db[9999]  # assuming this ID does not exist
