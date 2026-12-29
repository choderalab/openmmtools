#!/usr/local/bin/env python

# =============================================================================================
# MODULE DOCSTRING
# =============================================================================================

"""
Test custom integrators.

"""

# =============================================================================================
# GLOBAL IMPORTS
# =============================================================================================

import copy
import inspect
from openmmtools.multistate.pymbar import _pymbar_bar

from unittest import TestCase

import numpy as np
import pytest

try:
    import openmm
    from openmm import unit
except ImportError:  # OpenMM < 7.6
    from simtk import unit
    from simtk import openmm

from openmmtools import integrators, testsystems
from openmmtools.integrators import (
    ThermostatedIntegrator,
    AlchemicalNonequilibriumLangevinIntegrator,
    GHMCIntegrator,
    NoseHooverChainVelocityVerletIntegrator,
)


# =============================================================================================
# CONSTANTS
# =============================================================================================

kB = unit.BOLTZMANN_CONSTANT_kB * unit.AVOGADRO_CONSTANT_NA


# =============================================================================================
# UTILITY SUBROUTINES
# =============================================================================================


def get_all_custom_integrators(only_thermostated=False):
    """Return all CustomIntegrators in integrators.

    Parameters
    ----------
    only_thermostated : bool
        If True, only the CustomIntegrators inheriting from
        ThermostatedIntegrator are returned.

    Returns
    -------
    custom_integrators : list of tuples
        A list of tuples ('IntegratorName', IntegratorClass)

    """
    predicate = lambda x: (
        inspect.isclass(x)
        and issubclass(x, openmm.CustomIntegrator)
        and x != integrators.ThermostatedIntegrator
    )
    if only_thermostated:
        old_predicate = predicate  # Avoid infinite recursion.
        predicate = lambda x: old_predicate(x) and issubclass(
            x, integrators.ThermostatedIntegrator
        )
    custom_integrators = inspect.getmembers(integrators, predicate=predicate)
    return custom_integrators


def check_stability(
    integrator, test, platform=None, nsteps=100, temperature=300.0 * unit.kelvin
):
    """
    Check that the simulation does not explode over a number integration steps.

    Parameters
    ----------
    integrator : openmm.Integrator
       The integrator to test.
    test : testsystem
       The testsystem to test.

    """
    kT = kB * temperature

    # Create Context and initialize positions.
    if platform:
        context = openmm.Context(test.system, integrator, platform)
    else:
        context = openmm.Context(test.system, integrator)
    context.setPositions(test.positions)
    context.setVelocitiesToTemperature(temperature)  # TODO: Make deterministic.

    # Set integrator temperature
    if hasattr(integrator, "setTemperature"):
        integrator.setTemperature(temperature)

    # Take a number of steps.
    integrator.step(nsteps)

    # Check that simulation has not exploded.
    state = context.getState(getEnergy=True)
    potential = state.getPotentialEnergy() / kT
    if np.isnan(potential):
        raise Exception(
            "Potential energy for integrator %s became NaN." % integrator.__doc__
        )

    del context


def check_integrator_temperature(integrator, temperature, has_changed):
    """Check integrator temperature has has_kT_changed variables."""
    kT = temperature * integrators.kB
    temperature = temperature / unit.kelvin
    assert np.isclose(integrator.getTemperature() / unit.kelvin, temperature)
    assert np.isclose(
        integrator.getGlobalVariableByName("kT"),
        kT.value_in_unit_system(unit.md_unit_system),
    )
    assert np.isclose(
        integrator.kT.value_in_unit_system(unit.md_unit_system),
        kT.value_in_unit_system(unit.md_unit_system),
    )
    has_kT_changed = False
    if "has_kT_changed" in integrator.global_variable_names:
        has_kT_changed = integrator.getGlobalVariableByName("has_kT_changed")
    if has_kT_changed is not False:
        assert has_kT_changed == has_changed


def check_integrator_temperature_getter_setter(integrator):
    """Check that temperature setter/getter works correctly.

    Parameters
    ----------
    integrator : ThermostatedIntegrator
        An integrator just created and already bound to a context.

    """
    # The variable has_kT_changed is initialized correctly.
    temperature = integrator.getTemperature()
    check_integrator_temperature(integrator, temperature, 1)

    # At the first step step, the temperature-dependent constants are computed.
    integrator.step(1)
    check_integrator_temperature(integrator, temperature, 0)

    # Setting temperature update kT and has_kT_changed.
    temperature += 100 * unit.kelvin
    integrator.setTemperature(temperature)
    check_integrator_temperature(integrator, temperature, 1)

    # At the next step, temperature-dependent constants are recomputed.
    integrator.step(1)
    check_integrator_temperature(integrator, temperature, 0)


# =============================================================================================
# TESTS
# =============================================================================================


def test_stabilities():
    """
    Test integrators for stability over a short number of steps.

    """
    ts = testsystems  # shortcut
    test_cases = {
        "harmonic oscillator": ts.HarmonicOscillator(),
        "alanine dipeptide in implicit solvent": ts.AlanineDipeptideImplicit(),
    }
    custom_integrators = get_all_custom_integrators()

    for test_name, test in test_cases.items():
        for integrator_name, integrator_class in custom_integrators:
            integrator = integrator_class()
            # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
            # because it is being initialized without a system. That's OK.
            integrator.__doc__ = integrator_name
            check_stability.description = (
                "Testing {} for stability over a short number of "
                "integration steps of a {}."
            ).format(integrator_name, test_name)
            check_stability(integrator, test)


def test_integrator_decorators():
    integrator = integrators.HMCIntegrator(timestep=0.05 * unit.femtoseconds)
    testsystem = testsystems.IdealGas()
    nsteps = 25

    context = openmm.Context(testsystem.system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(300 * unit.kelvin)

    integrator.step(nsteps)

    assert integrator.n_accept == nsteps
    assert integrator.n_trials == nsteps
    assert integrator.acceptance_rate == 1.0


def test_nose_hoover_integrator():
    """
    Test Nose-Hoover thermostat by ensuring that a short run
    conserves the system and bath energy to a reasonable tolerance.
    Also test that the target temperature is rougly matched (+- 10 K).
    """
    temperature = 298 * unit.kelvin
    testsystem = testsystems.WaterBox()
    num_dof = (
        3 * testsystem.system.getNumParticles() - testsystem.system.getNumConstraints()
    )
    integrator = NoseHooverChainVelocityVerletIntegrator(testsystem.system, temperature)
    # Create Context and initialize positions.
    context = openmm.Context(testsystem.system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    integrator.step(200)  # Short equilibration
    energies = []
    temperatures = []
    for n in range(100):
        integrator.step(1)
        state = context.getState(getEnergy=True)
        # temperature
        kinE = state.getKineticEnergy()
        temp = (2.0 * kinE / (num_dof * unit.MOLAR_GAS_CONSTANT_R)).value_in_unit(
            unit.kelvin
        )
        temperatures.append(temp)
        # total energy
        KE = kinE.value_in_unit(unit.kilojoules_per_mole)
        PE = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        bathKE = integrator.getGlobalVariableByName("bathKE")
        bathPE = integrator.getGlobalVariableByName("bathPE")
        conserved = KE + PE + bathKE + bathPE
        energies.append(conserved)

    # Compute maximum deviation from the mean for conserved energies
    meanenergies = np.mean(energies)
    maxdeviation = np.amax(np.abs(energies - meanenergies) / meanenergies)
    assert maxdeviation < 1e-3

    # Coarse check for target temperature
    mean_temperature = np.mean(temperatures)
    assert (
        abs(mean_temperature - temperature.value_in_unit(unit.kelvin)) < 10.0
    ), mean_temperature


def test_pretty_formatting():
    """
    Test pretty-printing and pretty-formatting of integrators.
    """
    custom_integrators = get_all_custom_integrators()
    for integrator_name, integrator_class in custom_integrators:
        integrator = integrator_class()
        # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
        # because it is being initialized without a system. That's OK.

        if hasattr(integrator, "pretty_format"):
            # Check formatting as text
            text = integrator.pretty_format()
            # Check formatting as text with highlighted steps
            text = integrator.pretty_format(step_types_to_highlight=[5])
            # Check list format
            lines = integrator.pretty_format(as_list=True)
            msg = (
                "integrator.pretty_format(as_list=True) has %d lines while integrator has %d steps"
                % (len(lines), integrator.getNumComputations())
            )
            assert len(lines) == integrator.getNumComputations(), msg


def test_update_context_state_calls():
    """
    Ensure that all integrators only call addUpdateContextState() once.
    """
    custom_integrators = get_all_custom_integrators()
    for integrator_name, integrator_class in custom_integrators:
        integrator = integrator_class()
        # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
        # because it is being initialized without a system. That's OK.

        num_force_update = 0
        for i in range(integrator.getNumComputations()):
            step_type, target, expr = integrator.getComputationStep(i)

            if step_type == 5:
                num_force_update += 1

        msg = (
            "Integrator '%s' has %d calls to addUpdateContextState(), while there should be only one."
            % (integrator_name, num_force_update)
        )
        if hasattr(integrator, "pretty_format"):
            msg += "\n" + integrator.pretty_format(step_types_to_highlight=[5])
        assert num_force_update == 1, msg


def test_vvvr_shadow_work_accumulation():
    """When `measure_shadow_work==True`, assert that global `shadow_work` is initialized to zero and
    reaches a nonzero value after integrating a few dozen steps."""

    # test `measure_shadow_work=True` --> accumulation of a nonzero value in global `shadow_work`
    testsystem = testsystems.HarmonicOscillator()
    system, topology = testsystem.system, testsystem.topology
    temperature = 298.0 * unit.kelvin
    integrator = integrators.VVVRIntegrator(temperature, measure_shadow_work=True)
    context = openmm.Context(system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    assert (
        integrator.get_shadow_work(dimensionless=True) == 0
    ), "Shadow work should initially be zero."
    assert (
        integrator.get_shadow_work() / unit.kilojoules_per_mole == 0
    ), "integrator.get_shadow_work() should have units of energy."
    assert (
        integrator.shadow_work / unit.kilojoules_per_mole == 0
    ), "integrator.shadow_work should have units of energy."
    integrator.step(25)
    assert (
        integrator.get_shadow_work(dimensionless=True) != 0
    ), "integrator.get_shadow_work() should be nonzero after dynamics"

    integrator = integrators.VVVRIntegrator(temperature)
    context = openmm.Context(system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    integrator.step(25)

    del context, integrator


def test_baoab_heat_accumulation():
    """When `measure_heat==True`, assert that global `heat` is initialized to zero and
    reaches a nonzero value after integrating a few dozen steps."""

    # test `measure_shadow_work=True` --> accumulation of a nonzero value in global `shadow_work`
    testsystem = testsystems.HarmonicOscillator()
    system, topology = testsystem.system, testsystem.topology
    temperature = 298.0 * unit.kelvin
    integrator = integrators.BAOABIntegrator(temperature, measure_heat=True)
    context = openmm.Context(system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    assert (
        integrator.get_heat(dimensionless=True) == 0
    ), "Heat should initially be zero."
    assert (
        integrator.get_heat() / unit.kilojoules_per_mole == 0
    ), "integrator.get_heat() should have units of energy."
    assert (
        integrator.heat / unit.kilojoules_per_mole == 0
    ), "integrator.heat should have units of energy."
    integrator.step(25)
    assert (
        integrator.get_heat(dimensionless=True) != 0
    ), "integrator.get_heat() should be nonzero after dynamics"

    integrator = integrators.VVVRIntegrator(temperature)
    context = openmm.Context(system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    integrator.step(25)

    del context, integrator


def test_external_protocol_work_accumulation():
    """When `measure_protocol_work==True`, assert that global `protocol_work` is initialized to zero and
    reaches a zero value after integrating a few dozen steps without perturbation.

    By default (`measure_protocol_work=False`), assert that there is no global name for `protocol_work`."""

    testsystem = testsystems.HarmonicOscillator()
    system, topology = testsystem.system, testsystem.topology
    temperature = 298.0 * unit.kelvin
    integrator = integrators.ExternalPerturbationLangevinIntegrator(
        splitting="O V R V O", temperature=temperature
    )
    context = openmm.Context(system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    # Check that initial step accumulates no protocol work
    assert (
        integrator.get_protocol_work(dimensionless=True) == 0
    ), "Protocol work should be 0 initially"
    assert (
        integrator.get_protocol_work() / unit.kilojoules_per_mole == 0
    ), "Protocol work should have units of energy"
    integrator.step(1)
    assert (
        integrator.get_protocol_work(dimensionless=True) == 0
    ), "There should be no protocol work."
    # Check that a single step accumulates protocol work
    pe_1 = context.getState(getEnergy=True).getPotentialEnergy()
    perturbed_K = 99.0 * unit.kilocalories_per_mole / unit.angstroms**2
    context.setParameter("testsystems_HarmonicOscillator_K", perturbed_K)
    pe_2 = context.getState(getEnergy=True).getPotentialEnergy()
    integrator.step(1)
    assert (
        integrator.get_protocol_work(dimensionless=True) != 0
    ), "There should be protocol work after perturbing."
    assert integrator.protocol_work == (
        pe_2 - pe_1
    ), "The potential energy difference should be equal to protocol work."
    del context, integrator

    integrator = integrators.VVVRIntegrator(temperature)
    context = openmm.Context(system, integrator)
    context.setPositions(testsystem.positions)
    context.setVelocitiesToTemperature(temperature)
    integrator.step(25)
    del context, integrator


class TestExternalPerturbationLangevinIntegrator(TestCase):
    def create_system(
        self,
        testsystem,
        parameter_name,
        parameter_initial,
        temperature=298.0 * unit.kelvin,
        platform_name="Reference",
    ):
        """
        Create an example system to be used by other tests
        """
        system, topology = testsystem.system, testsystem.topology
        integrator = integrators.ExternalPerturbationLangevinIntegrator(
            splitting="O V R V O", temperature=temperature
        )

        # Create the context
        platform = openmm.Platform.getPlatformByName(platform_name)
        if platform_name in ["CPU", "CUDA", "HIP"]:
            try:
                platform.setPropertyDefaultValue("DeterministicForces", "true")
            except Exception as e:
                mm_min_version = "7.2.0"
                if (
                    platform_name == "CPU"
                    and openmm.version.short_version < mm_min_version
                ):
                    print(
                        f"Deterministic CPU forces not present in versions of OpenMM prior to {mm_min_version}"
                    )
                else:
                    raise e
        context = openmm.Context(system, integrator, platform)
        context.setParameter(parameter_name, parameter_initial)
        context.setPositions(testsystem.positions)
        context.setVelocitiesToTemperature(temperature)

        return context, integrator

    def run_ncmc(
        self,
        context,
        integrator,
        temperature,
        nsteps,
        parameter_name,
        parameter_initial,
        parameter_final,
    ):
        """
        A simple example of NCMC to be used with unit tests. The protocol work should be reset each time this command
        is called.

        Returns
        -------
        external_protocol_work: float
            the protocol work calculated with context.getState()
        integrator_protocol_work: float
            the protocol work calculated inside the integrator.
        """

        kT = kB * temperature

        external_protocol_work = 0.0
        integrator.step(1)
        for step in range(nsteps):
            lambda_value = float(step + 1) / float(nsteps)
            parameter_value = (
                parameter_initial * (1 - lambda_value) + parameter_final * lambda_value
            )
            initial_energy = context.getState(getEnergy=True).getPotentialEnergy()
            context.setParameter(parameter_name, parameter_value)
            final_energy = context.getState(getEnergy=True).getPotentialEnergy()
            external_protocol_work += (final_energy - initial_energy) / kT
            integrator.step(1)

        integrator_protocol_work = integrator.get_protocol_work(dimensionless=True)

        return external_protocol_work, integrator_protocol_work

    def test_initial_protocol_work(self):
        """
        Ensure the protocol work is initially zero and remains zero after a number of integrator steps.
        """
        try:
            from openmm import app
        except ImportError:  # OpenMM < 7.6
            from simtk.openmm import app
        parameter_name = "lambda_electrostatics"
        temperature = 298.0 * unit.kelvin
        parameter_initial = 1.0
        platform_name = "CPU"
        nonbonded_method = "CutoffPeriodic"

        # Create the system
        testsystem = testsystems.AlchemicalWaterBox(
            nonbondedMethod=getattr(app, nonbonded_method)
        )
        testsystem.system.addForce(
            openmm.MonteCarloBarostat(1 * unit.atmospheres, temperature, 2)
        )
        context, integrator = self.create_system(
            testsystem, parameter_name, parameter_initial, temperature, platform_name
        )

        assert integrator.get_protocol_work(dimensionless=True) == 0
        integrator.step(5)
        assert np.allclose(integrator.get_protocol_work(dimensionless=True), 0)

    def test_reset_protocol_work(self):
        """
        Make sure the protocol work that is accumulated internally by the langevin integrator matches the protocol
        is correctly reset with the reset_protocol_work() command.
        """
        try:
            from openmm import app
        except ImportError:  # OpenMM < 7.6
            from simtk.openmm import app

        parameter_name = "lambda_electrostatics"
        temperature = 298.0 * unit.kelvin
        parameter_initial = 1.0
        parameter_final = 0.0
        platform_name = "CPU"
        nonbonded_method = "CutoffPeriodic"

        # Creating the test system with a high frequency barostat.
        testsystem = testsystems.AlchemicalAlanineDipeptide(
            nonbondedMethod=getattr(app, nonbonded_method)
        )
        context, integrator = self.create_system(
            testsystem, parameter_name, parameter_initial, temperature, platform_name
        )

        # Number of NCMC steps
        nsteps = 20
        niterations = 3

        # Running several rounds of configuration updates and NCMC
        for i in range(niterations):
            integrator.step(5)
            # Reseting the protocol work inside the integrator
            integrator.reset_protocol_work()
            integrator.reset()
            external_protocol_work, integrator_protocol_work = self.run_ncmc(
                context,
                integrator,
                temperature,
                nsteps,
                parameter_name,
                parameter_initial,
                parameter_final,
            )
            assert abs(external_protocol_work - integrator_protocol_work) < 1.0e-5

    def test_ncmc_update_parameters_in_context(self):
        """
        Testing that the protocol work is correctly calculated in cases when the parameters are updated using
        context.updateParametersInContext() and the integrator is a compound integrator. The NCMC scheme tested below
        is based on the one used by the saltswap and protons code-bases.
        """
        try:
            from openmm import app
        except ImportError:  # OpenMM < 7.6
            from simtk.openmm import app

        from openmmtools.constants import kB

        size = 20.0
        temperature = 298.0 * unit.kelvin
        kT = kB * temperature
        nonbonded_method = "CutoffPeriodic"
        platform_name = "CPU"
        timestep = 1.0 * unit.femtoseconds
        collision_rate = 90.0 / unit.picoseconds

        wbox = testsystems.WaterBox(
            box_edge=size * unit.angstrom,
            cutoff=9.0 * unit.angstrom,
            nonbondedMethod=getattr(app, nonbonded_method),
        )

        integrator = integrators.ExternalPerturbationLangevinIntegrator(
            splitting="V R O R V",
            temperature=temperature,
            timestep=timestep,
            collision_rate=collision_rate,
        )

        # Create context
        platform = openmm.Platform.getPlatformByName(platform_name)
        context = openmm.Context(wbox.system, integrator, platform)
        context.setPositions(wbox.positions)
        context.setPositions(wbox.positions)
        context.setVelocitiesToTemperature(temperature)

        def switchoff(omm_force, omm_context, frac=0.9):
            omm_force.setParticleParameters(
                0,
                charge=-0.834 * frac,
                sigma=0.3150752406575124 * frac,
                epsilon=0.635968 * frac,
            )
            omm_force.setParticleParameters(
                1, charge=0.417 * frac, sigma=0, epsilon=1 * frac
            )
            omm_force.setParticleParameters(
                2, charge=0.417 * frac, sigma=0, epsilon=1 * frac
            )
            omm_force.updateParametersInContext(omm_context)

        def switchon(omm_force, omm_context):
            omm_force.setParticleParameters(
                0, charge=-0.834, sigma=0.3150752406575124, epsilon=0.635968
            )
            omm_force.setParticleParameters(1, charge=0.417, sigma=0, epsilon=1)
            omm_force.setParticleParameters(2, charge=0.417, sigma=0, epsilon=1)
            omm_force.updateParametersInContext(omm_context)

        # Get Nonbonded force from system -- Note: order may vary by platform. Don't expect a specific index.
        for force in wbox.system.getForces():
            if isinstance(force, openmm.NonbondedForce):
                nonbonded_force = force
                break
        else:
            raise ValueError("No nonbonded force found in the system.")

        # Number of NCMC steps
        nsteps = 20
        niterations = 3

        for i in range(niterations):
            external_protocol_work = 0.0
            integrator.reset_protocol_work()
            integrator.step(1)
            for step in range(nsteps):
                fraction = float(step + 1) / float(nsteps)
                initial_energy = context.getState(getEnergy=True).getPotentialEnergy()
                switchoff(nonbonded_force, context, frac=fraction)
                final_energy = context.getState(getEnergy=True).getPotentialEnergy()
                external_protocol_work += (final_energy - initial_energy) / kT
                integrator.step(1)
            integrator_protocol_work = integrator.get_protocol_work(dimensionless=True)
            assert abs(external_protocol_work - integrator_protocol_work) < 1.0e-5
            # Return to unperturbed state
            switchon(nonbonded_force, context)

    def test_protocol_work_accumulation_harmonic_oscillator(self):
        """Testing protocol work accumulation for ExternalPerturbationLangevinIntegrator with HarmonicOscillator"""
        testsystem = testsystems.HarmonicOscillator()
        parameter_name = "testsystems_HarmonicOscillator_x0"
        parameter_initial = 0.0 * unit.angstroms
        parameter_final = 10.0 * unit.angstroms
        for platform_name in ["Reference", "CPU"]:
            self.compare_external_protocol_work_accumulation(
                testsystem,
                parameter_name,
                parameter_initial,
                parameter_final,
                platform_name=platform_name,
            )

    def test_protocol_work_accumulation_waterbox(self):
        """Testing protocol work accumulation for ExternalPerturbationLangevinIntegrator with AlchemicalWaterBox"""
        try:
            from openmm import app
        except ImportError:  # OpenMM < 7.6
            from simtk.openmm import app
        parameter_name = "lambda_electrostatics"
        parameter_initial = 1.0
        parameter_final = 0.0
        platform_names = [
            openmm.Platform.getPlatform(index).getName()
            for index in range(openmm.Platform.getNumPlatforms())
        ]
        for nonbonded_method in ["CutoffPeriodic"]:
            testsystem = testsystems.AlchemicalWaterBox(
                nonbondedMethod=getattr(app, nonbonded_method),
                box_edge=12.0 * unit.angstroms,
                cutoff=5.0 * unit.angstroms,
            )
            for platform_name in platform_names:
                name = "{} {} {}".format(
                    testsystem.name, nonbonded_method, platform_name
                )
                self.compare_external_protocol_work_accumulation(
                    testsystem,
                    parameter_name,
                    parameter_initial,
                    parameter_final,
                    platform_name=platform_name,
                    name=name,
                )

    def test_protocol_work_accumulation_waterbox_barostat(
        self, temperature=300 * unit.kelvin
    ):
        """
        Testing protocol work accumulation for ExternalPerturbationLangevinIntegrator with AlchemicalWaterBox with barostat.
        For brevity, only using CutoffPeriodic as the non-bonded method.
        """
        try:
            from openmm import app
        except ImportError:  # OpenMM < 7.6
            from simtk.openmm import app
        parameter_name = "lambda_electrostatics"
        parameter_initial = 1.0
        parameter_final = 0.0
        platform_names = [
            openmm.Platform.getPlatform(index).getName()
            for index in range(openmm.Platform.getNumPlatforms())
        ]
        nonbonded_method = "CutoffPeriodic"
        testsystem = testsystems.AlchemicalWaterBox(
            nonbondedMethod=getattr(app, nonbonded_method),
            box_edge=12.0 * unit.angstroms,
            cutoff=5.0 * unit.angstroms,
        )

        # Adding the barostat with a high frequency
        testsystem.system.addForce(
            openmm.MonteCarloBarostat(1 * unit.atmospheres, temperature, 2)
        )

        for platform_name in platform_names:
            name = f"{testsystem.name} {nonbonded_method} {platform_name}"
            self.compare_external_protocol_work_accumulation(
                testsystem,
                parameter_name,
                parameter_initial,
                parameter_final,
                platform_name=platform_name,
                name=name,
            )

    def compare_external_protocol_work_accumulation(
        self,
        testsystem,
        parameter_name,
        parameter_initial,
        parameter_final,
        platform_name="Reference",
        name=None,
    ):
        """Compare external work accumulation between Reference and CPU platforms."""

        if name is None:
            name = testsystem.name

        from openmmtools.constants import kB

        temperature = 298.0 * unit.kelvin
        kT = kB * temperature

        context, integrator = self.create_system(
            testsystem,
            parameter_name,
            parameter_initial,
            temperature=temperature,
            platform_name="Reference",
        )

        external_protocol_work = 0.0
        nsteps = 20
        integrator.step(1)
        for step in range(nsteps):
            lambda_value = float(step + 1) / float(nsteps)
            parameter_value = (
                parameter_initial * (1 - lambda_value) + parameter_final * lambda_value
            )
            initial_energy = context.getState(getEnergy=True).getPotentialEnergy()
            context.setParameter(parameter_name, parameter_value)
            final_energy = context.getState(getEnergy=True).getPotentialEnergy()
            external_protocol_work += (final_energy - initial_energy) / kT

            integrator.step(1)
            integrator_protocol_work = integrator.get_protocol_work(dimensionless=True)

            message = "\n"
            message += "protocol work discrepancy noted for {} on platform {}\n".format(
                name, platform_name
            )
            message += (
                "step %5d : external %16e kT | integrator %16e kT | difference %16e kT"
                % (
                    step,
                    external_protocol_work,
                    integrator_protocol_work,
                    external_protocol_work - integrator_protocol_work,
                )
            )
            self.assertAlmostEqual(
                external_protocol_work, integrator_protocol_work, msg=message
            )

        del context, integrator


def test_temperature_getter_setter():
    """Test that temperature setter and getter modify integrator variables."""
    temperature = 350 * unit.kelvin
    test = testsystems.HarmonicOscillator()
    custom_integrators = get_all_custom_integrators()
    thermostated_integrators = dict(get_all_custom_integrators(only_thermostated=True))

    for integrator_name, integrator_class in custom_integrators:
        # If this is not a ThermostatedIntegrator, the interface should not be added.
        if integrator_name not in thermostated_integrators:
            integrator = integrator_class()
            # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
            # because it is being initialized without a system. That's OK.
            assert ThermostatedIntegrator.is_thermostated(integrator) is False
            assert ThermostatedIntegrator.restore_interface(integrator) is False
            assert not hasattr(integrator, "getTemperature")
            continue

        # Test original integrator.
        check_integrator_temperature_getter_setter.description = (
            "Test temperature setter and " "getter of {}"
        ).format(integrator_name)
        integrator = integrator_class(temperature=temperature)
        # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
        # because it is being initialized without a system. That's OK.
        context = openmm.Context(test.system, integrator)
        context.setPositions(test.positions)

        # Integrator temperature is initialized correctly.
        check_integrator_temperature(integrator, temperature, 1)
        check_integrator_temperature_getter_setter(integrator)
        del context

        # Test Context integrator wrapper.
        check_integrator_temperature_getter_setter.description = (
            "Test temperature wrapper " "of {}"
        ).format(integrator_name)
        integrator = integrator_class()
        # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
        # because it is being initialized without a system. That's OK.
        context = openmm.Context(test.system, integrator)
        context.setPositions(test.positions)
        integrator = context.getIntegrator()

        # Setter and getter should be added successfully.
        assert ThermostatedIntegrator.is_thermostated(integrator) is True
        assert ThermostatedIntegrator.restore_interface(integrator) is True
        assert isinstance(integrator, integrator_class)
        check_integrator_temperature_getter_setter(integrator)
        del context


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_thermostated_integrators_reject_invalid_temperature(value):
    """Thermostated integrators reject negative and non-finite temperatures."""
    temperature = value * unit.kelvin
    for integrator_name, integrator_class in get_all_custom_integrators(only_thermostated=True):
        with pytest.raises(ValueError, match="temperature must be finite and non-negative"):
            integrator_class(temperature=temperature)

        integrator = integrator_class(temperature=300 * unit.kelvin)
        with pytest.raises(ValueError, match="temperature must be finite and non-negative"):
            integrator.setTemperature(temperature)
        # A rejected value leaves the previous temperature in place.
        check_integrator_temperature(integrator, 300 * unit.kelvin, 1)


def test_andersen_integrator_collision_rate():
    """AndersenVelocityVerletIntegrator rejects negative and non-finite collision rates."""
    for value in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="collision_rate must be finite and non-negative"):
            integrators.AndersenVelocityVerletIntegrator(collision_rate=value / unit.picoseconds)

    # A zero collision rate (no thermostat collisions) is still accepted.
    integrator = integrators.AndersenVelocityVerletIntegrator(collision_rate=0.0 / unit.picoseconds)
    assert integrator.getGlobalVariableByName("p_collision") == 0.0


def test_restorable_integrator_copy():
    """Check that ThermostatedIntegrator copies the correct class and attributes."""
    thermostated_integrators = get_all_custom_integrators(only_thermostated=True)
    for integrator_name, integrator_class in thermostated_integrators:
        integrator = integrator_class()
        # NoseHooverChainVelocityVerletIntegrator will print a severe warning here,
        # because it is being initialized without a system. That's OK.
        integrator_copied = copy.deepcopy(integrator)
        assert isinstance(integrator_copied, integrator_class)
        assert set(integrator_copied.__dict__.keys()) == set(integrator.__dict__.keys())


def run_alchemical_langevin_integrator(nsteps=0, splitting="O { V R H R V } O"):
    """Check that the AlchemicalLangevinSplittingIntegrator reproduces the analytical free energy difference for a harmonic oscillator deformation, using BAR.
    Up to 6*sigma is tolerated for error.
    The total work (protocol work + shadow work) is used.
    """

    # max deviation from the calculated free energy
    NSIGMA_MAX = 6
    n_iterations = 200  # number of forward and reverse protocols

    # These are the alchemical functions that will be used to control the system
    temperature = 298.0 * unit.kelvin
    sigma = 1.0 * unit.angstrom  # stddev of harmonic oscillator
    kT = kB * temperature  # thermal energy
    beta = 1.0 / kT  # inverse thermal energy
    K = kT / sigma**2  # spring constant corresponding to sigma
    mass = 39.948 * unit.amu
    period = unit.sqrt(mass / K)  # period of harmonic oscillator
    timestep = period / 20.0
    collision_rate = 1.0 / period
    dF_analytical = 1.0
    parameters = dict()
    parameters["testsystems_HarmonicOscillator_x0"] = (0 * sigma, 2 * sigma)
    parameters["testsystems_HarmonicOscillator_U0"] = (0 * kT, 1 * kT)
    alchemical_functions = {
        "forward": {
            name: "(1-lambda)*{:f} + lambda*{:f}".format(
                value[0].value_in_unit_system(unit.md_unit_system),
                value[1].value_in_unit_system(unit.md_unit_system),
            )
            for (name, value) in parameters.items()
        },
        "reverse": {
            name: "(1-lambda)*{:f} + lambda*{:f}".format(
                value[1].value_in_unit_system(unit.md_unit_system),
                value[0].value_in_unit_system(unit.md_unit_system),
            )
            for (name, value) in parameters.items()
        },
    }

    # Create harmonic oscillator testsystem
    testsystem = testsystems.HarmonicOscillator(K=K, mass=mass)
    system = testsystem.system
    positions = testsystem.positions

    # Get equilibrium samples from initial and final states
    burn_in = 5 * 20  # 5 periods
    thinning = 5 * 20  # 5 periods

    # Collect forward and reverse work values
    directions = ["forward", "reverse"]
    work = {direction: np.zeros([n_iterations], np.float64) for direction in directions}
    platform = openmm.Platform.getPlatformByName("Reference")
    for direction in directions:
        positions = testsystem.positions

        # Create equilibrium and nonequilibrium integrators
        equilibrium_integrator = GHMCIntegrator(
            temperature=temperature, collision_rate=collision_rate, timestep=timestep
        )
        nonequilibrium_integrator = AlchemicalNonequilibriumLangevinIntegrator(
            temperature=temperature,
            collision_rate=collision_rate,
            timestep=timestep,
            alchemical_functions=alchemical_functions[direction],
            splitting=splitting,
            nsteps_neq=nsteps,
            measure_shadow_work=True,
        )

        # Create compound integrator
        compound_integrator = openmm.CompoundIntegrator()
        compound_integrator.addIntegrator(equilibrium_integrator)
        compound_integrator.addIntegrator(nonequilibrium_integrator)

        # Create Context
        context = openmm.Context(system, compound_integrator, platform)
        context.setPositions(positions)

        # Collect work samples
        for iteration in range(n_iterations):
            #
            # Generate equilibrium sample
            #

            compound_integrator.setCurrentIntegrator(0)
            equilibrium_integrator.reset()
            compound_integrator.step(thinning)

            #
            # Generate nonequilibrium work sample
            #

            compound_integrator.setCurrentIntegrator(1)
            nonequilibrium_integrator.reset()

            # Check initial conditions after reset
            current_lambda = nonequilibrium_integrator.getGlobalVariableByName("lambda")
            assert current_lambda == 0.0, (
                "initial lambda should be 0.0 (was %f)" % current_lambda
            )
            current_step = nonequilibrium_integrator.getGlobalVariableByName("step")
            assert current_step == 0.0, (
                "initial step should be 0 (was %f)" % current_step
            )

            compound_integrator.step(
                max(1, nsteps)
            )  # need to execute at least one step
            work[direction][iteration] = nonequilibrium_integrator.get_total_work(
                dimensionless=True
            )

            # Check final conditions before reset
            current_lambda = nonequilibrium_integrator.getGlobalVariableByName("lambda")
            assert (
                current_lambda == 1.0
            ), "final lambda should be 1.0 (was {:f}) for splitting {}".format(
                current_lambda, splitting
            )
            current_step = nonequilibrium_integrator.getGlobalVariableByName("step")
            assert int(current_step) == max(1, nsteps), (
                "final step should be %d (was %f) for splitting %s"
                % (max(1, nsteps), current_step, splitting)
            )
            nonequilibrium_integrator.reset()

        # Clean up
        del context
        del compound_integrator

    results = _pymbar_bar(work["forward"], work["reverse"])
    nsigma = np.abs(results["Delta_f"] - dF_analytical) / results["dDelta_f"]

    print(
        "analytical DeltaF: {:12.4f}, DeltaF: {:12.4f}, dDeltaF: {:12.4f}, nsigma: {:12.1f}".format(
            dF_analytical,
            results["Delta_f"],
            results["dDelta_f"],
            nsigma,
        )
    )

    if nsigma > NSIGMA_MAX:
        raise Exception(
            "The free energy difference for the nonequilibrium switching for splitting '%s' and %d steps is not zero within statistical error."
            % (splitting, nsteps)
        )


def test_periodic_langevin_integrator(
    splitting="H V R O R V H",
    ncycles=40,
    nsteps_neq=1000,
    nsteps_eq=1000,
    write_trajectory=False,
):
    """
    Test PeriodicNonequilibriumIntegrator

    Parameters
    ----------
    integrator_flavor : openmmtools.integrator.PeriodicNonequilibriumIntegrator (or subclass)
        integrator to run
    ncycles : int, optional, default=40
        number of cycles
    nsteps_neq : int, optional, default=1000
        number of forward/backward annealing steps
    nsteps_eq : int, optional, default=1000
        number of equilibration steps to run at endstates before annealing
    write_trajectory : bool, optional, default=True
        If True, will generate a PDB file that contains the harmonic oscillator trajectory
    """
    # max deviation from the calculated free energy
    NSIGMA_MAX = 6

    # These are the alchemical functions that will be used to control the system
    temperature = 298.0 * unit.kelvin
    sigma = 1.0 * unit.angstrom  # stddev of harmonic oscillator
    kT = kB * temperature  # thermal energy
    beta = 1.0 / kT  # inverse thermal energy
    K = kT / sigma**2  # spring constant corresponding to sigma
    mass = 39.948 * unit.amu
    period = unit.sqrt(mass / K)  # period of harmonic oscillator
    timestep = period / 20.0
    collision_rate = 1.0 / period
    dF_analytical = 5.0
    parameters = dict()
    displacement = 10 * sigma
    parameters["testsystems_HarmonicOscillator_x0"] = (0 * sigma, displacement)
    parameters["testsystems_HarmonicOscillator_U0"] = (0 * kT, 5 * kT)
    integrator_kwargs = {
        "temperature": temperature,
        "collision_rate": collision_rate,
        "timestep": timestep,
        "measure_shadow_work": False,
        "measure_heat": False,
    }
    alchemical_functions = {
        name: "(1-lambda)*{:f} + lambda*{:f}".format(
            value[0].value_in_unit_system(unit.md_unit_system),
            value[1].value_in_unit_system(unit.md_unit_system),
        )
        for (name, value) in parameters.items()
    }
    # Create harmonic oscillator testsystem
    testsystem = testsystems.HarmonicOscillator(K=K, mass=mass)
    system = testsystem.system
    positions = testsystem.positions
    topology = testsystem.topology

    # Create integrator
    from openmmtools.integrators import PeriodicNonequilibriumIntegrator

    integrator = PeriodicNonequilibriumIntegrator(
        alchemical_functions=alchemical_functions,
        splitting=splitting,
        nsteps_eq=nsteps_eq,
        nsteps_neq=nsteps_neq,
        **integrator_kwargs,
    )
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    context.setPositions(positions)

    nsteps_per_cycle = nsteps_eq + nsteps_neq + nsteps_eq + nsteps_neq
    assert integrator.getGlobalVariableByName("n_steps_per_cycle") == nsteps_per_cycle

    if write_trajectory:
        try:
            from openmm.app import PDBFile
        except ImportError:  # OpenMM < 7.6
            from simtk.openmm.app import PDBFile
        filename = "neq-trajectory.pdb"
        print(f"Writing trajectory to {filename}")
        with open(filename, "w") as outfile:
            # Write reference
            import copy

            pos1 = copy.deepcopy(positions)
            pos2 = copy.deepcopy(positions)
            pos2[0, 0] += displacement
            PDBFile.writeModel(topology, pos1, outfile)
            PDBFile.writeModel(topology, pos2, outfile)

            interval = 10
            PDBFile.writeModel(topology, positions, outfile, modelIndex=0)
            for step in range(0, 2 * nsteps_per_cycle, interval):
                integrator.step(interval)
                positions = context.getState(getPositions=True).getPositions(
                    asNumpy=True
                )
                PDBFile.writeModel(topology, positions, outfile, modelIndex=step)

                PDBFile.writeModel(topology, pos1, outfile)
                PDBFile.writeModel(topology, pos2, outfile)

        # Reset the integrator
        integrator.reset()

    step = 0
    for cycle in range(2):
        # eq (0)
        for i in range(nsteps_eq):
            integrator.step(1)
            step += 1
            assert integrator.getGlobalVariableByName("step") == (
                step % nsteps_per_cycle
            )
            assert np.isclose(integrator.getGlobalVariableByName("lambda"), 0.0)
        # neq (0 -> 1)
        for i in range(nsteps_neq):
            integrator.step(1)
            step += 1
            assert integrator.getGlobalVariableByName("step") == (
                step % nsteps_per_cycle
            )
            assert np.isclose(
                integrator.getGlobalVariableByName("lambda"), (i + 1) / nsteps_neq
            ), f'{step} {integrator.getGlobalVariableByName("lambda")}'
        # eq (1)
        for i in range(nsteps_eq):
            integrator.step(1)
            step += 1
            assert integrator.getGlobalVariableByName("step") == (
                step % nsteps_per_cycle
            )
            assert np.isclose(integrator.getGlobalVariableByName("lambda"), 1.0)
        # neq (1 -> 0)
        for i in range(nsteps_neq):
            integrator.step(1)
            step += 1
            assert integrator.getGlobalVariableByName("step") == (
                step % nsteps_per_cycle
            )
            assert np.isclose(
                integrator.getGlobalVariableByName("lambda"), 1 - (i + 1) / nsteps_neq
            )

    assert np.isclose(integrator.getGlobalVariableByName("lambda"), 0.0)

    # Reset the integrator
    integrator.reset()

    forward_works, reverse_works = list(), list()
    for _ in range(ncycles):
        # Equilibrium (lambda = 0)
        integrator.step(nsteps_eq)
        # Forward (0 -> 1)
        initial_work = integrator.get_protocol_work(dimensionless=True)
        integrator.step(nsteps_neq)
        final_work = integrator.get_protocol_work(dimensionless=True)
        forward_work = final_work - initial_work
        forward_works.append(forward_work)
        # Equilibrium (lambda = 1)
        integrator.step(nsteps_eq)
        # Reverse work (1 -> 0)
        initial_work = integrator.get_protocol_work(dimensionless=True)
        integrator.step(nsteps_neq)
        final_work = integrator.get_protocol_work(dimensionless=True)
        reverse_work = final_work - initial_work
        reverse_works.append(reverse_work)

    print(np.array(forward_works).std())
    print(np.array(reverse_works).std())

    results = _pymbar_bar(np.array(forward_works), np.array(reverse_works))
    nsigma = np.abs(results["Delta_f"] - dF_analytical) / results["dDelta_f"]
    assert np.isclose(integrator.getGlobalVariableByName("lambda"), 0.0)
    print(
        "analytical DeltaF: {:12.4f}, DeltaF: {:12.4f}, dDeltaF: {:12.4f}, nsigma: {:12.1f}".format(
            dF_analytical,
            results["Delta_f"],
            results["dDelta_f"],
            nsigma,
        )
    )

    if nsigma > NSIGMA_MAX:
        raise Exception(
            f"The free energy difference for the nonequilibrium switching for splitting {splitting} is not zero within statistical error."
        )

    # Clean up
    del context
    del integrator


def test_alchemical_langevin_integrator():
    for splitting in ["O V R H R V O", "H R V O V R H", "O { V R H R V } O"]:
        for nsteps in [0, 1, 10]:
            run_alchemical_langevin_integrator(splitting=splitting, nsteps=nsteps)


if __name__ == "__main__":
    test_alchemical_langevin_integrator()
