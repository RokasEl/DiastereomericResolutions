import concurrent.futures
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, rdFingerprintGenerator
from torch_pca import PCA
from tqdm import tqdm

from DiastereomericResolutions.main.molecule_db import MoleculeDatabase

# --- Global Configurations and Initializations ---
FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=1024, includeChirality=True
)
ACID_PATTERN = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
WORK_DIR = Path("/home/re344/rds/hpc-work/DiastereomericResolutions")
CHEMBL_DB_PATH = "/rds/user/re344/hpc-work/data/chembl_35/chembl_35_sqlite/chembl_35.db"
GEOM_DATA_PATH = "/home/re344/rds/hpc-work/MolDiff/data/geom_drug/mol_summary.csv"

DATA_FILES = [
    "ChiralSeparationCleanedDisclosable.csv",
    "ChiralSeparationCleanedWithNoisyDataDisclosable.csv",
    "ProspectiveExperimentalValidationCleaned.csv",
    "ProspectiveExperimentScreenWithPreds.csv",
    "ResolutionsWithCrystalStructuresFixed.csv",
]
OUTPUT_DATA_DIR = WORK_DIR / "output_data_for_plotting"
OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _calculate_fingerprints(db_path: str, start_idx: int, end_idx: int):
    db = sqlite3.connect(db_path)
    chunk_size = end_idx - start_idx
    mols = db.execute(
        "SELECT * FROM compound_structures LIMIT ? OFFSET ?", (chunk_size, start_idx)
    ).fetchall()
    smiles = [tup[-1] for tup in mols]
    fingerprint_gen = FINGERPRINT_GENERATOR
    fingerprints = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = fingerprint_gen.GetFingerprint(mol)
            fingerprints.append(fp)
    db.close()
    return fingerprints


def calculate_parallel_fingerprints(db_path: str, n_processes: int = 8):
    db = sqlite3.connect(db_path)
    total = db.execute("SELECT COUNT(*) FROM compound_structures").fetchone()[0]
    db.close()
    chunk_size = total // n_processes
    ranges = [
        (
            (i * chunk_size, (i + 1) * chunk_size)
            if i < n_processes - 1
            else (i * chunk_size, total)
        )
        for i in range(n_processes)
    ]
    all_fingerprints = []
    failed_chunks = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_processes) as executor:
        futures = {
            executor.submit(_calculate_fingerprints, db_path, start, end): (start, end)
            for start, end in ranges
        }
        for future in tqdm(futures, total=len(futures), desc="Processing chunks"):
            start, end = futures[future]
            try:
                chunk_fingerprints = future.result()
                all_fingerprints.extend(chunk_fingerprints)
            except Exception as e:
                print(f"\nError processing chunk {start}-{end}:")
                print(f"Exception: {type(e).__name__}: {e!s}")
                failed_chunks.append((start, end))

    if failed_chunks:
        print("\nFailed chunks:")
        for start, end in failed_chunks:
            print(f"  Chunk {start}-{end}")
        raise RuntimeError(f"{len(failed_chunks)} chunks failed to process")
    return all_fingerprints


@torch.no_grad()
def _apply_pca_iteratively(fingerprints, pca_model, batch_size=10_000):
    pca_fingerprints = []
    for i in tqdm(
        range(0, len(fingerprints), batch_size),
        desc="PCA transform",
        total=len(fingerprints) // batch_size,
        ncols=80,
    ):
        batch = fingerprints[i : i + batch_size]
        batch_tensor = torch.tensor(np.array([fp for fp in batch])).float().to("cuda")
        pca_batch = pca_model.transform(batch_tensor)
        pca_fingerprints.extend(pca_batch.cpu().numpy())
    return np.array(pca_fingerprints)


def _single_process_geomdrugs(start_idx, end_idx):
    geom_df = pd.read_csv(
        "/home/re344/rds/hpc-work/MolDiff/data/geom_drug/mol_summary.csv", index_col=0
    )
    geom_df = geom_df.query("~smiles.isna()")
    geom_smiles = geom_df.smiles.unique()
    geom_mols = [
        Chem.MolFromSmiles(smiles) for smiles in geom_smiles[start_idx:end_idx]
    ]
    geom_fps = [FINGERPRINT_GENERATOR.GetFingerprint(mol) for mol in geom_mols]
    return geom_mols, geom_fps


def parallel_process_geomdrugs(num_processes=32):
    geom_df = pd.read_csv(
        "/home/re344/rds/hpc-work/MolDiff/data/geom_drug/mol_summary.csv", index_col=0
    )
    geom_df = geom_df.query("~smiles.isna()")
    geom_smiles = geom_df.smiles.unique()
    num_total = len(geom_smiles)
    chunk_size = num_total // num_processes
    ranges = [
        (
            (i * chunk_size, (i + 1) * chunk_size)
            if i < num_processes - 1
            else (i * chunk_size, num_total)
        )
        for i in range(num_processes)
    ]
    all_mols = []
    all_fingerprints = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = {
            executor.submit(_single_process_geomdrugs, start, end): (start, end)
            for start, end in ranges
        }
        for future in tqdm(futures, total=len(futures), desc="Processing chunks"):
            start, end = futures[future]
            try:
                chunk_mols, chunk_fps = future.result()
                all_mols.extend(chunk_mols)
                all_fingerprints.extend(chunk_fps)
            except Exception as e:
                print(f"\nError processing chunk {start}-{end}:")
                print(f"Exception: {type(e).__name__}: {e!s}")
    return all_mols, all_fingerprints


def _calculate_qed(smiles):
    mols = [Chem.MolFromSmiles(smi) for smi in smiles]
    qeds = [QED.qed(mol) for mol in mols if mol is not None]
    return qeds


def parallel_qed(all_smiles, num_processes=4):
    smiles_chunks = [all_smiles[i : i + 1000] for i in range(0, len(all_smiles), 1000)]
    all_qeds = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = {
            executor.submit(_calculate_qed, chunk): chunk for chunk in smiles_chunks
        }
        for future in tqdm(futures, total=len(futures), desc="Calculating QED"):
            chunk = futures[future]
            try:
                qeds = future.result()
                all_qeds.extend(qeds)
            except Exception as e:
                print(f"\nError processing chunk {chunk}:")
                print(f"Exception: {type(e).__name__}: {e!s}")
    return all_qeds


def bulk_mean_sim(fps, subset: int = 10_000):
    mean_sims = np.zeros(len(fps))
    random_subsets = np.random.choice(
        len(fps), size=min(len(fps), subset), replace=False
    )
    for i, fp1 in tqdm(enumerate(fps), desc="Calculating mean Tanimoto"):
        comparison_fps = [fps[j] for j in random_subsets]
        mean_sims[i] = np.mean(
            [DataStructs.BulkTanimotoSimilarity(fp1, comparison_fps)]
        )
    return mean_sims


def main():
    # Load the chembl fingerprints and compute the PCA on a subset.
    pca_fingerprint_paths = {
        "chembl": OUTPUT_DATA_DIR / "chembl_fingerprints_pca.npy",
        "geom": OUTPUT_DATA_DIR / "geom_drugs_fingerprints_pca.npy",
        "our": OUTPUT_DATA_DIR / "our_fingerprints_pca.npy",
    }
    pca_needed = any(not path.exists() for path in pca_fingerprint_paths.values())
    if pca_needed:
        chembl_fingerprints = calculate_parallel_fingerprints(
            CHEMBL_DB_PATH, n_processes=16
        )
        pca_model = PCA(n_components=2)
        with torch.no_grad():
            fit_data = (
                torch.tensor(np.array([fp for fp in chembl_fingerprints[:1_000_000]]))
                .float()
                .to("cuda")
            )
            pca_model.fit(fit_data)
        chembl_pca_fingerprints = _apply_pca_iteratively(
            chembl_fingerprints, pca_model, batch_size=10_000
        )
        del chembl_fingerprints
        np.save(
            OUTPUT_DATA_DIR / "chembl_fingerprints_pca.npy",
            chembl_pca_fingerprints,
        )
    else:
        chembl_pca_fingerprints = np.load(pca_fingerprint_paths["chembl"])
        our_pca_fingerprints = np.load(pca_fingerprint_paths["our"])
        geom_pca_fingerprints = np.load(pca_fingerprint_paths["geom"])

    # Load our mols
    all_smiles = set()
    for data_file in DATA_FILES:
        df = pd.read_csv(WORK_DIR / f"Data/{data_file}", index_col=0)
        all_smiles.update(df["reactant"])
        all_smiles.update(df["separator"])
    mol_db = MoleculeDatabase(WORK_DIR / "molecules.db")
    # Fast enough w/o multiprocessing
    mol_ids = {mol_db.get_molecule_id(smiles) for smiles in all_smiles}
    mols = {mol_id: Chem.MolFromSmiles(mol_db[mol_id]) for mol_id in mol_ids}
    has_acid = {
        mol_id: mols[mol_id].HasSubstructMatch(ACID_PATTERN) for mol_id in mol_ids
    }
    fps = {
        mol_id: FINGERPRINT_GENERATOR.GetFingerprint(mol)
        for mol_id, mol in mols.items()
    }
    our_mean_sims = bulk_mean_sim(list(fps.values()), subset=min(len(fps), 10_000))
    np.save(OUTPUT_DATA_DIR / "our_mean_sims.npy", our_mean_sims)
    np.save(
        OUTPUT_DATA_DIR / "our_data_has_acid.npy", np.array(list(has_acid.values()))
    )
    # GeomDrugs data
    geom_mols, geom_fps = parallel_process_geomdrugs(num_processes=16)
    geom_smiles = [Chem.MolToSmiles(mol) for mol in geom_mols]
    print(f"GeomDrugs: {len(geom_smiles)} unique smiles")

    qed_paths = {
        "geom": OUTPUT_DATA_DIR / "geom_drugs_qed.npy",
        "our": OUTPUT_DATA_DIR / "our_qed.npy",
    }
    qed_calculation_required = any(not path.exists() for path in qed_paths.values())
    if qed_calculation_required:
        geom_qed = parallel_qed(geom_smiles, num_processes=16)
        our_smiles_no_enantimers = [Chem.MolToSmiles(mol) for mol in mols.values()]
        our_qed = parallel_qed(our_smiles_no_enantimers, num_processes=2)
        np.save(qed_paths["geom"], geom_qed)
        np.save(qed_paths["our"], our_qed)
    else:
        geom_qed = np.load(qed_paths["geom"])
        our_qed = np.load(qed_paths["our"])
    print(f"GeomDrugs QED: {np.quantile(geom_qed, [0.1, 0.5, 0.9])}")
    print(f"Our QED: {np.quantile(our_qed, [0.1, 0.5, 0.9])}")
    geom_mean_sims_path = OUTPUT_DATA_DIR / "geom_drugs_mean_sims.npy"
    if geom_mean_sims_path.exists():
        geom_mean_sims = np.load(geom_mean_sims_path)
    else:
        geom_mean_sims = bulk_mean_sim(
            list(geom_fps), subset=min(len(geom_fps), 10_000)
        )
        np.save(geom_mean_sims_path, geom_mean_sims)
    print(f"GeomDrugs similarity: {np.quantile(geom_mean_sims, [0.1, 0.5, 0.9])}")
    print(f"Our similarity: {np.quantile(our_mean_sims, [0.1, 0.5, 0.9])}")
    if pca_needed:
        our_pca_fingerprints = _apply_pca_iteratively(
            list(fps.values()), pca_model, batch_size=10_000
        )
        np.save(
            pca_fingerprint_paths["our"],
            our_pca_fingerprints,
        )
        geom_pca_fingerprints = _apply_pca_iteratively(
            geom_fps, pca_model, batch_size=10_000
        )
        np.save(
            pca_fingerprint_paths["geom"],
            geom_pca_fingerprints,
        )


if __name__ == "__main__":
    main()
