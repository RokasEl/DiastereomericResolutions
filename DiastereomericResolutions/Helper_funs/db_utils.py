import logging
import random
import time
from dataclasses import dataclass
from functools import wraps

import pandas as pd

from DiastereomericResolutions.main.molecule_db import MoleculeDatabase


@dataclass
class RetryConfig:
    times: int = 10
    delay: float = 0.5
    max_delay: float = 60.0
    exponential: bool = True


def retry(exceptions, config: RetryConfig):
    """
    Retry Decorator
    Retries the wrapped function/method `times` times if the exceptions listed
    in ``exceptions`` are thrown
    :param times: The number of times to repeat the wrapped function/method
    :type times: Int
    :param Exceptions: Lists of exceptions that trigger a retry attempt
    :type Exceptions: Tuple of Exceptions
    """

    def decorator(func):
        @wraps(func)
        def newfn(*args, **kwargs):
            attempt = 0
            while attempt < config.times:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempt += 1
                    logging.warning(
                        f"Caught exception {e} - retrying {attempt}/{config.times}"
                    )
                    sleep_time = (
                        config.delay * (2**attempt)
                        if config.exponential
                        else config.delay
                    )
                    sleep_time = min(sleep_time, config.max_delay)
                    sleep_time += random.uniform(0, 1.0)
                    time.sleep(sleep_time)

            return func(*args, **kwargs)

        return newfn

    return decorator

def _get_needed_pairs(df:pd.DataFrame, db:MoleculeDatabase) -> set[tuple[int, int]]:
    """
    Extracts needed reactant-separator pairs from a DataFrame.

    Args:
        df: DataFrame with 'reactant' and 'separator' columns.
        db: MoleculeDatabase object.

    Returns:
        A set of (reactant_idx, separator_idx) pairs found in the DataFrame.
    """
    needed_pairs = set()
    if "reactant" not in df.columns or "separator" not in df.columns:
        logging.error("DataFrame must contain 'reactant' and 'separator' columns.")
        return needed_pairs  # Return empty set if columns missing

    for _, row in df.iterrows():
        reactant_idx = db.get_molecule_id(row["reactant"])
        separator_idx = db.get_molecule_id(row["separator"])
        needed_pairs.add((reactant_idx, separator_idx))
    logging.info(f"Found {len(needed_pairs)} pairs in DataFrame.")
    return needed_pairs

def _get_needed_pairs_from_file(
    data_path: str, db: MoleculeDatabase
) -> set[tuple[int, int]]:
    """
    Processes a single CSV data file to extract needed reactant-separator pairs.

    Args:
        data_path: Path to the CSV data file.
        db: MoleculeDatabase object.

    Returns:
        A set of (reactant_idx, separator_idx) pairs found in the file.
    """
    try:
        df = pd.read_csv(data_path, index_col=0)
    except FileNotFoundError:
        logging.error(f"Data file not found: {data_path}")
        return set()  # Return empty set if file not found
    except Exception as e:
        logging.error(f"Error reading data file {data_path}: {e}")
        return set()  # Return empty set if error reading

    return _get_needed_pairs(df, db)
