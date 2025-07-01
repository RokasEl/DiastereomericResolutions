import logging

import pandas as pd
from typer import Option, Typer

from DiastereomericResolutions.Helper_funs.utils import configure_logging
from DiastereomericResolutions.main.molecule_db import MoleculeDatabase

app = Typer()


@app.command()
def add_to_db(
    data_path: str = Option(..., help="Path to the CSV data file."),
    columns: list[str] = Option(
        ["reactant", "separator"],
        help="List of column names in the CSV containing SMILES.",
    ),
    db_path: str = Option("./molecules.db", help="Path to the molecule database file."),
):
    """
    Adds unique molecules from specified CSV columns to the molecule database and counts new additions.
    """
    configure_logging()
    try:
        data = pd.read_csv(data_path, index_col=0)
    except FileNotFoundError:
        logging.error(f"CSV file not found at: {data_path}")
        return
    except Exception as e:
        logging.error(f"Error reading CSV file: {e}")
        return

    db = MoleculeDatabase(db_path)
    logging.info(f"Adding molecules to database: {db_path}")

    initial_smiles_set = db.unique_smiles

    for col in columns:
        if col not in data.columns:
            logging.warning(f"Column '{col}' not found in CSV. Skipping column.")
            continue

        logging.info(f"Processing column: '{col}'")
        for smi in data[col].dropna().unique():
            try:
                db.get_molecule_id(smi)
            except ValueError as e:
                logging.warning(
                    f"Invalid SMILES in column '{col}': '{smi}'. Error: {e}"
                )
            except Exception as e:
                logging.error(
                    f"Error processing SMILES '{smi}' from column '{col}': {e}"
                )

    final_smiles_set = db.unique_smiles
    new_mol_count = len(final_smiles_set) - len(initial_smiles_set)
    logging.info(f"Added {new_mol_count} new molecules to the database in this run.")
    db.close_connection()


if __name__ == "__main__":
    app()
