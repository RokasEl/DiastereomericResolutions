import logging
from pathlib import Path
from sys import stdout

from openff.interchange import Interchange
from openff.toolkit import Molecule
from openff.toolkit.typing.engines.smirnoff import ForceField
from openff.toolkit.utils.exceptions import UndefinedStereochemistryError
from openmm import System, app, unit
from openmm.openmm import LangevinIntegrator
from openmmtools.forces import HarmonicRestraintForce
from rdkit import Chem

from ..Helper_funs.utils import get_alias
from . import PRECOMPUTED_CHARGES
from .md_config import MDConfig
from .znh5md_reporter import TrackedProperties, ZnH5Reporter

femtosecond = unit.femto * unit.second


def label_atoms_residue(mol: Molecule, label: str) -> None:
    for atom in mol.atoms:
        atom.metadata["residue_name"] = label


# For some molecules, openmm fails to generate charges with default settings
# In such cases, used antechamber manually and stored in PRECOMPUTED_CHARGES


def get_interchange(smi1: str, smi2: str, ff: ForceField) -> Interchange:
    mols = []
    smiles = [smi1, smi2]
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=False)
        try:
            mol = Molecule.from_rdkit(mol)
        except UndefinedStereochemistryError as e:
            logging.warning(f"Undefined stereochemistry in {s}: {e}")
            # Most likely a phosphorus group, which is not relevant, or a N=C bond, which again
            # would flip in solution anyway
            mol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
        mol.generate_conformers(n_conformers=1)
        mols.append(mol)

    for smi, mol in zip(smiles, mols, strict=True):
        mol: Molecule
        charges = (
            PRECOMPUTED_CHARGES.get(smi)
            if PRECOMPUTED_CHARGES.get(smi) is not None
            else PRECOMPUTED_CHARGES.get(get_alias(smi))
        ) # usually None
        if charges is not None:
            mol.partial_charges = unit.Quantity(charges, unit.elementary_charge)
            continue
        try:
            mol.assign_partial_charges("am1bcc")
        except ValueError as e:
            raise ValueError(f"Could not assign charges to {smi}") from e

    assert len(mols) == 2
    label_atoms_residue(mols[0], "reactant")
    label_atoms_residue(mols[1], "separator")
    interchange = Interchange.from_smirnoff(ff, mols, charge_from_molecules=mols)
    return interchange


def get_system_initial_conditions(
    interchange: Interchange, restorative_constant: float = 0.05
) -> tuple[System, app.Topology, unit.Quantity, HarmonicRestraintForce]:
    openmm_sys = interchange.to_openmm()
    topology = interchange.to_openmm_topology()
    positions_mag = interchange.positions.magnitude
    mol1_indices = [
        atom.index for atom in topology.atoms() if atom.residue.name == "reactant"
    ]
    mol2_indices = [
        atom.index for atom in topology.atoms() if atom.residue.name == "separator"
    ]
    mol1_max_z = positions_mag[mol1_indices, 2].max()
    mol2_min_z = positions_mag[mol2_indices, 2].min()
    positions_mag[mol2_indices, 2] += (
        mol1_max_z - mol2_min_z + 0.2
    )  # openmm length unit is nm, so 0.2 nm is 2 angstrom
    positions = unit.Quantity(positions_mag, unit.nano * unit.meter)
    constant = restorative_constant * unit.kilocalories_per_mole / unit.nanometer**2  # type: ignore
    restorative_force = HarmonicRestraintForce(
        constant,
        mol1_indices,
        mol2_indices,
        controlling_parameter_name="restorative_force",
    )
    return openmm_sys, topology, positions, restorative_force


def _equilibrate(
    simulation: app.Simulation, n_steps: int = 10_000, timestep: float = 0.25
):
    simulation.minimizeEnergy()
    simulation.integrator.setStepSize(unit.Quantity(timestep, femtosecond))
    simulation.step(n_steps)


def _production(simulation: app.Simulation, n_steps: int = 10_000, timestep: float = 2):
    simulation.integrator.setStepSize(unit.Quantity(timestep, femtosecond))
    simulation.step(n_steps)


def run_pair_conformer_generation(
    smi1: str,
    smi2: str,
    save_path: Path,
    simulation_name: str = "md",
    md_config: MDConfig = MDConfig(),
):
    ff = ForceField(md_config.forcefield_name)
    try:
        interchange = get_interchange(smi1, smi2, ff)
    except Exception as e:
        logging.error(f"Error in getting interchange: {e}")
        return
    openmm_sys, topology, positions, restorative_force = get_system_initial_conditions(
        interchange
    )
    openmm_sys.addForce(restorative_force)
    integrator = LangevinIntegrator(
        unit.Quantity(md_config.target_temp, unit.kelvin),
        unit.Quantity(1.0, 1 / femtosecond),  # type: ignore
        unit.Quantity(1, femtosecond),
    )
    simulation = app.Simulation(topology, openmm_sys, integrator)
    simulation.context.setPositions(positions)
    simulation.reporters.append(
        app.StateDataReporter(
            stdout, 1000, step=True, potentialEnergy=True, temperature=True
        )
    )
    logging.info(f"Equilibrating {simulation_name}")
    _equilibrate(
        simulation,
        n_steps=md_config.equilibration_steps,
        timestep=md_config.equilibration_dt,
    )
    logging.info(f"Running production {simulation_name}")
    tracked_props = TrackedProperties(
        step=True, temperature=True, potential_energy=True, forces=True
    )
    frequency = unit.Quantity(md_config.save_interval_fs, femtosecond) / unit.Quantity(
        md_config.production_dt, femtosecond
    )
    save_path_posix = save_path.expanduser().as_posix()
    simulation.reporters.append(
        ZnH5Reporter(save_path_posix, frequency, tracked_props, overwrite=True)
    )
    _production(
        simulation, n_steps=md_config.production_steps, timestep=md_config.production_dt
    )
    logging.info(f"Finished {simulation_name}")
