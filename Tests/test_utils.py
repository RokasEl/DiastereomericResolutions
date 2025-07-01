import unittest

from DiastereomericResolutions.Helper_funs.utils import (
    canonicalize_smiles,
    get_alias,
    get_canonical_and_alias,
)


class TestSmilesFormatting(unittest.TestCase):
    def test_canonicalize_smiles_valid(self):
        smiles = "C[C@H](O)Cl"
        smiles2 = "Cl[C@@H](O)C"
        canon = canonicalize_smiles(smiles)
        canon2 = canonicalize_smiles(smiles2)
        self.assertIsInstance(canon, str)
        self.assertIn("@", canon)
        self.assertIn("@", canon2)
        self.assertEqual(canon, canon2)

    def test_canonicalize_smiles_invalid(self):
        with self.assertRaises(ValueError):
            canonicalize_smiles("C1CC")  # incomplete ring closure

    def test_get_alias_inversion(self):
        # Applying get_alias twice should return the original string.
        smiles = "C[C@H](O)Cl"
        alias = get_alias(smiles)
        self.assertEqual(get_alias(alias), smiles)

    def test_enantiomers_mapping(self):
        # Enantiomers should map to the same canonical representation.
        smi1 = "C[C@H](O)Cl"
        smi2 = get_alias(smi1)  # generate the enantiomer
        canon1, alias1 = get_canonical_and_alias(smi1)
        canon2, alias2 = get_canonical_and_alias(smi2)
        self.assertEqual(min(canon1, alias1), min(canon2, alias2))
