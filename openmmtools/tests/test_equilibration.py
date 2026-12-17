"""Tests for gentle equilibration."""

import openmm
from openmm import app, unit
import pytest

from openmmtools.utils.equilibration import run_gentle_equilibration


@pytest.mark.parametrize("eom", ["MD", "MD_interpolate"])
@pytest.mark.parametrize("n_steps", [1, 100, 125, 200])
def test_equilibration_step_count(eom, n_steps, tmp_path, monkeypatch):
    """Check the real context's step count when the final positions are read."""
    topology = app.Topology()
    residue = topology.addResidue("AR", topology.addChain())
    topology.addAtom("Ar", app.element.argon, residue)
    system = openmm.System()
    system.addParticle(40.0)
    positions = [openmm.Vec3(0, 0, 0)] * unit.nanometer
    stage = {
        "EOM": eom,
        "n_steps": n_steps,
        "temperature": 100 * unit.kelvin,
        "temperature_end": 300 * unit.kelvin,
        "ensemble": "NVT",
        "restraint_selection": None,
        "collision_rate": 1 / unit.picosecond,
        "timestep": 1 * unit.femtosecond,
    }
    step_counts = []
    get_state = openmm.Context.getState

    def record_steps(context, *args, **kwargs):
        if kwargs.get("getPositions"):
            step_counts.append(context.getStepCount())
        return get_state(context, *args, **kwargs)

    monkeypatch.setattr(openmm.Context, "getState", record_steps)
    run_gentle_equilibration(
        topology, positions, system, [stage], str(tmp_path / "final.pdb"),
        platform_name="Reference", save_box_vectors=False,
    )
    assert step_counts == [n_steps]
