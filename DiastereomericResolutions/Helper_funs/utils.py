import logging
import sys
from functools import lru_cache
from pathlib import Path

from rdkit import Chem


def ensure_dir(path):
    import os

    directory = os.path.dirname(path)
    if not os.path.exists(directory):
        os.makedirs(directory)


@lru_cache(maxsize=1000)
def canonicalize_smiles(smiles: str) -> str:
    """Return canonical SMILES with stereochemistry preserved."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def get_alias(smiles: str) -> str:
    """Return the flipped version of the SMILES string."""
    return (
        smiles.replace("@@", "__DOUBLE_AT__")
        .replace("@", "@@")
        .replace("__DOUBLE_AT__", "@")
    )


@lru_cache(maxsize=1000)
def get_canonical_and_alias(smiles) -> tuple[str, str]:
    smiles = smiles.strip()  # Remove leading/trailing whitespace
    can_smiles = canonicalize_smiles(smiles)
    alias = get_alias(can_smiles)
    return min((can_smiles, alias), (alias, can_smiles))


def configure_logging(logpath: Path | str | None = None, verbose: bool = False) -> None:
    logging_format = "%(asctime)s %(filename)s%(lineno)d %(levelname)s:\t%(message)s"
    datefmt = "%Y%m%d:%H%M%S"
    handlers = [logging.StreamHandler()]
    if logpath is not None:
        file_handler = logging.FileHandler(logpath, mode="a")
        handlers.append(file_handler)  # type: ignore
    logging.basicConfig(
        format=logging_format,
        datefmt=datefmt,
        level=logging.DEBUG if verbose else logging.INFO,
        handlers=handlers,
    )

    def handle_exception(exc_type, exc_value, exc_traceback):
        """Handles uncaught exceptions and logs them."""
        if issubclass(exc_type, KeyboardInterrupt):
            # Call the default excepthook for KeyboardInterrupt exceptions
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger = logging.getLogger()  # Get the root logger
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))

    sys.excepthook = handle_exception

    return None
