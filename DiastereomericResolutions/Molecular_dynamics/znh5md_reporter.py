import pathlib
import pprint
import time
from dataclasses import dataclass

import numpy as np
import openmm
from ase import Atoms
from openmm import app, unit
from znh5md import IO


@dataclass
class TrackedProperties:
    step: bool = False
    time: bool = False
    potential_energy: bool = False
    kinetic_energy: bool = False
    total_energy: bool = False
    forces: bool = False
    temperature: bool = False
    volume: bool = False
    velocities: bool = False
    density: bool = False
    simulation_speed: bool = False
    elapsed_time: bool = False

    @classmethod
    def all(cls):
        return cls(
            step=True,
            time=True,
            potential_energy=True,
            kinetic_energy=True,
            total_energy=True,
            forces=True,
            temperature=True,
            volume=True,
            velocities=True,
            density=True,
            simulation_speed=True,
            elapsed_time=True,
        )

    @property
    def info_keys(self):
        return (
            "step",
            "time",
            "potential_energy",
            "kinetic_energy",
            "temperature",
            "volume",
            "density",
            "simulation_speed",
            "elapsed_time",
        )

    @property
    def array_keys(self):
        return ("velocities", "forces")

    def __str__(self) -> str:
        return pprint.pformat(self.__dict__)


class ZnH5Reporter:
    """
    A class to track MD trajectories using the ZnH5 package. Positions are always tracked.
    """

    def __init__(
        self,
        file: str,
        reportInterval: int,
        tracked_properties: TrackedProperties,
        overwrite: bool = False,
    ):
        self._report_interval = reportInterval
        if overwrite and pathlib.Path(file).exists():
            pathlib.Path(file).unlink()
        elif pathlib.Path(file).exists():
            raise ValueError(f"File {file} already exists.")
        self.io = IO(file, use_ase_calc=False)
        self.tracked_properties = tracked_properties
        self._need_energy = any(
            (
                tracked_properties.potential_energy,
                tracked_properties.kinetic_energy,
                tracked_properties.total_energy,
                tracked_properties.temperature,
            )
        )
        self._initialized = False

    def describeNextReport(self, simulation: app.Simulation) -> tuple:
        until_next_report = (
            self._report_interval - simulation.currentStep % self._report_interval
        )
        return (
            until_next_report,
            True,  # positions are always tracked
            self.tracked_properties.velocities,
            self.tracked_properties.forces,
            self._need_energy,
        )

    def report(self, simulation, state):
        if not self._initialized:
            self._initial_clock_time = time.time()
            self._initial_simulation_time = state.getTime()
            self._initial_steps = simulation.currentStep
            self._initialized = True
        self._check_for_errors(simulation, state)
        atoms = self._construct_atoms(simulation, state)
        info_values, array_values = self._construct_report_values(simulation, state)
        for key, value in info_values.items():
            atoms.info[key] = value
        for key, value in array_values.items():
            atoms.arrays[key] = value
        self.io.append(atoms)

    def _construct_report_values(self, simulation: app.Simulation, state: openmm.State):
        info_values = {}
        array_values = {}
        for value_name in self.tracked_properties.info_keys:
            if getattr(self.tracked_properties, value_name):
                info_values[value_name] = self._get_value(simulation, state, value_name)
        for value_name in self.tracked_properties.array_keys:
            if getattr(self.tracked_properties, value_name):
                array_values[value_name] = self._get_value(
                    simulation, state, value_name
                )
        return info_values, array_values

    def _get_value(
        self, simulation: app.Simulation, state: openmm.State, value_name: str
    ):
        box = state.getPeriodicBoxVectors()
        volume = box[0][0] * box[1][1] * box[2][2]
        clock_time = time.time()
        if value_name == "step":
            return simulation.currentStep
        if value_name == "time":
            return state.getTime().value_in_unit(unit.picoseconds)  # type: ignore
        if value_name == "potential_energy":
            return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if value_name == "kinetic_energy":
            return state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        if value_name == "total_energy":
            return state.getKineticEnergy().value_in_unit(
                unit.kilojoule_per_mole
            ) + state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)  # type: ignore
        if value_name == "forces":
            return state.getForces(asNumpy=True)
        if value_name == "positions":
            return state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)  # type: ignore
        if value_name == "temperature":
            integrator = simulation.context.getIntegrator()
            if hasattr(integrator, "computeSystemTemperature"):
                return integrator.computeSystemTemperature().value_in_unit(unit.kelvin)
            else:
                dof = self._calculate_degrees_of_freedom(simulation.system)
                return (
                    2 * state.getKineticEnergy() / (dof * unit.MOLAR_GAS_CONSTANT_R)
                ).value_in_unit(unit.kelvin)
        if value_name == "volume":
            return volume.value_in_unit(unit.nanometer**3)  # type: ignore
        if value_name == "velocities":
            return state.getVelocities(asNumpy=True)
        if value_name == "density":
            total_mass = self._calculate_total_mass(simulation.system)
            return (total_mass / volume).value_in_unit(
                unit.gram / unit.item / unit.milliliter  # type: ignore
            )
        if value_name == "simulation_speed":
            elapsed_days = (clock_time - self._initial_clock_time) / 86400
            elapsed_simulation_time = (
                state.getTime() - self._initial_simulation_time
            ).value_in_unit(
                unit.nanoseconds  # type: ignore
            )
            return elapsed_simulation_time / elapsed_days
        if value_name == "elapsed_time":
            return clock_time - self._initial_clock_time
        raise ValueError(f"Unknown value_name: {value_name}")

    def _construct_atoms(
        self,
        simulation: app.Simulation,
        state: openmm.State,
    ) -> Atoms:
        elements = [x.element for x in simulation.topology.atoms()]
        symbols = [x.symbol if x is not None else "X" for x in elements]
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)  # type: ignore
        cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
        atoms = Atoms(symbols=symbols, positions=positions, cell=cell)
        return atoms

    @staticmethod
    def _calculate_degrees_of_freedom(system: openmm.System):
        """
        Taken from the OpenMM Reporter class.
        """
        dof = 0
        for i in range(system.getNumParticles()):
            if system.getParticleMass(i) > 0 * unit.dalton:  # type: ignore
                dof += 3
        for i in range(system.getNumConstraints()):
            p1, p2, _ = system.getConstraintParameters(i)
            if (
                system.getParticleMass(p1) > 0 * unit.dalton  # type: ignore
                or system.getParticleMass(p2) > 0 * unit.dalton  # type: ignore
            ):
                dof -= 1
        if any(
            isinstance(system.getForce(i), openmm.CMMotionRemover)
            for i in range(system.getNumForces())
        ):
            dof -= 3
        return dof

    @staticmethod
    def _calculate_total_mass(system: openmm.System):
        mass = unit.Quantity(0, unit.dalton)
        for i in range(system.getNumParticles()):
            mass += system.getParticleMass(i)
        return mass

    def _check_for_errors(self, simulation: app.Simulation, state: openmm.State):
        if self._need_energy:
            potential_energy = self._get_value(simulation, state, "potential_energy")
            pot_e = np.array(potential_energy)
            if np.isnan(pot_e):
                raise ValueError("Potential energy is NaN.")
            if np.isinf(pot_e):
                raise ValueError("Potential energy is infinite.")
        if self.tracked_properties.forces:
            forces = self._get_value(simulation, state, "forces")
            forces = np.asarray(forces)
            if np.isnan(forces).any():
                raise ValueError("Forces contain NaN.")
            if np.isinf(forces).any():
                raise ValueError("Forces contain infinite values.")
