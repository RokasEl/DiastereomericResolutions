import sqlite3

from ..Helper_funs.utils import get_canonical_and_alias


class MoleculeDatabase:
    def __init__(self, db_filename: str = "molecules.db"):
        self.db_filename = db_filename
        self.conn = None  # Connection will be created when needed

    def _connect(self):
        """Internal method to establish database connection."""
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_filename)
            self._initialize_db()
        return self.conn

    def _initialize_db(self):
        """Internal method to create table if it doesn't exist."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS molecules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                smiles TEXT UNIQUE,
                alias TEXT UNIQUE
            )
        """
        )
        conn.commit()

    def __len__(self):
        """Return the number of molecules in the database."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM molecules")
        return cur.fetchone()[0]

    @property
    def unique_smiles(self) -> set[str]:
        """Return a set of all unique SMILES strings in the database."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT smiles FROM molecules")
        return {row[0] for row in cur.fetchall()}

    def __getitem__(self, molecule_id: int):
        """Get the canonical SMILES for a given molecule ID."""
        return self.get_smiles_by_id(molecule_id)

    def get_molecule_id(self, smiles: str) -> int:
        """
        Get the ID for a given SMILES string.
        If the SMILES (or its alias) is not in the database, it's added.
        Returns the molecule ID (integer).
        """
        conn = self._connect()
        cur = conn.cursor()
        can_smiles, alias = get_canonical_and_alias(smiles)

        # Check if either canonical SMILES or alias exists
        cur.execute(
            "SELECT id FROM molecules WHERE smiles = ? OR alias = ?",
            (can_smiles, alias),
        )
        row = cur.fetchone()
        if row:
            return row[0]  # Return existing ID

        # Not found, insert new record
        try:  # Try to insert canonical smiles
            cur.execute(
                "INSERT INTO molecules (smiles, alias) VALUES (?, ?)",
                (can_smiles, alias),
            )
            conn.commit()
            assert cur.lastrowid is not None
            return cur.lastrowid  # Return newly inserted ID
        except sqlite3.IntegrityError as e:  # Handle case where alias is already present but canonical SMILES is new (unlikely with canonicalization, but good to handle)
            conn.rollback()  # Rollback the failed insert
            cur.execute("SELECT id FROM molecules WHERE alias = ?", (alias,))
            row = cur.fetchone()
            if row:
                return row[0]  # Return ID of existing alias record
            else:  # This should ideally not happen if UNIQUE constraint is working correctly.
                raise Exception(
                    "IntegrityError but alias not found. Database inconsistency?"
                ) from e

    def get_smiles_by_id(self, molecule_id) -> str:
        """
        Retrieve the canonical SMILES for a given molecule ID.
        Returns the canonical SMILES string, or None if ID not found.
        """
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT smiles FROM molecules WHERE id = ?", (molecule_id,))
        row = cur.fetchone()
        if row:
            return row[0]
        else:
            raise IndexError(f"ID {molecule_id} not found in database.")

    def close_connection(self):
        """Close the database connection if it's open."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def __del__(self):
        """Ensure connection is closed when the object is deleted (as a safety net)."""
        self.close_connection()
