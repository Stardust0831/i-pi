"""Fixed Cartesian degrees of freedom in CUDA graph steps."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from ipi_tests.unit_tests.engine.inputs import (
    HARMONIC,
    PROPERTIES,
    TOLERANCE,
    harmonic_input,
    write_input,
)
from ipi_tests.unit_tests.engine.test_cuda_graphs import CUDA, cuda, graph_step

torch = pytest.importorskip("torch")


def fixed_dof_input(nbeads, ensemble, partial=False, bias=False):
    """Harmonic forces, nonuniform active beads and identical fixed positions."""

    root = ET.fromstring(harmonic_input(nbeads=nbeads, timestep=0.002))
    motion = root.find("system/motion")
    ET.SubElement(motion, "fixatoms_dof" if partial else "fixatoms").text = (
        "[1, 3]" if partial else "[1]"
    )
    if ensemble == "nvt":
        motion.find("dynamics").set("mode", "nvt")
        thermostat = ET.SubElement(motion.find("dynamics"), "thermostat", mode="nm_gle")
        matrix = np.tile([0.1, 0.03, -0.03, 0.2], nbeads)
        ET.SubElement(thermostat, "A", shape=f"({nbeads},2,2)").text = str(
            matrix.tolist()
        )
    if bias:
        ff = ET.SubElement(root, "ffdirect", name="bias")
        ET.SubElement(ff, "pes").text = "harmonic"
        ET.SubElement(ff, "parameters").text = "{k1: 0.2}"
        forces = ET.SubElement(root.find("system/ensemble"), "bias")
        ET.SubElement(forces, "force", forcefield="bias")
    return ET.tostring(root, encoding="unicode")


@cuda
@pytest.mark.parametrize("nbeads", [1, 4, 8])
@pytest.mark.parametrize("ensemble", ["nve", "nvt"])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_fixed_dof_replay(
    nbeads, ensemble, partial, bias, simulation, device_random, monkeypatch
):
    """Actual replays retain constraints, active dynamics, bias and energy accounting."""

    from ipi.utils.cudagraphs import _Segment

    calls = []
    original = _Segment.replay

    def replay(segment):
        calls.append(segment.graph)
        return original(segment)

    monkeypatch.setattr(_Segment, "replay", replay)
    xml = fixed_dof_input(nbeads, ensemble, partial, bias)
    fixed = [1, 3] if partial else [3, 4, 5]
    active = [i for i in range(6) if i not in fixed]
    with simulation(xml, **CUDA) as eager, simulation(xml, **CUDA, jit=True) as graph:
        a, b = eager.syslist[0], graph.syslist[0]
        initial = b.beads.q.clone()
        for step in range(8):
            eager.run_step(step)
            graph.run_step(step)
            assert graph_step(graph) is not None
            torch.testing.assert_close(b.beads.q, a.beads.q, **TOLERANCE)
            torch.testing.assert_close(b.beads.p, a.beads.p, **TOLERANCE)
            torch.testing.assert_close(
                b.beads.q[:, fixed], initial[:, fixed], rtol=0, atol=1e-12
            )
            torch.testing.assert_close(
                b.beads.p[:, fixed],
                torch.zeros_like(b.beads.p[:, fixed]),
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                float(b.ensemble.eens), float(a.ensemble.eens), **TOLERANCE
            )
            for name in PROPERTIES:
                np.testing.assert_allclose(
                    graph.properties(name), eager.properties(name), **TOLERANCE
                )
        assert torch.any(b.beads.q[:, active] != initial[:, active])
        assert torch.any(b.forces.f != 0)
        assert calls and all(isinstance(g, torch.cuda.CUDAGraph) for g in calls)
        assert len(calls) == 5 * len(graph_step(graph).segments)
        np.testing.assert_equal(graph.prng.state, eager.prng.state)


@cuda
def test_fixed_momentum_energy_replay(simulation, monkeypatch):
    """Each replay removes newly supplied normal-mode momentum and books its energy."""

    from ipi.utils.cudagraphs import GraphReplay

    with simulation(fixed_dof_input(4, "nve", partial=True), **CUDA) as sim:
        system = sim.syslist[0]
        replay = GraphReplay(system.motion.integrator.pconstraints)
        count = []
        original = replay.replay

        def counted():
            count.append(None)
            return original()

        monkeypatch.setattr(replay, "replay", counted)
        fixed = [1, 3]
        for step in range(8):
            supplied = (
                torch.arange(24, device="cuda", dtype=torch.float64).reshape(4, 6)
                * (step + 1)
                / 100
            )
            system.nm.pnm_[:] = supplied
            before = float(system.ensemble.eens)
            removed = float(
                0.5 * (supplied[:, fixed] ** 2 / system.nm.dynm3[:, fixed]).sum()
            )
            replay()
            assert removed > 0
            np.testing.assert_allclose(
                float(system.ensemble.eens) - before, removed, **TOLERANCE
            )
            torch.testing.assert_close(
                system.nm.pnm[:, fixed],
                torch.zeros_like(supplied[:, fixed]),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                system.nm.pnm[:, [0, 2, 4, 5]], supplied[:, [0, 2, 4, 5]], **TOLERANCE
            )
        assert len(replay.segments) == 1 and len(count) == 5


@cuda
@pytest.mark.parametrize("case", ["nvt_langevin", "npt_isotropic", "pimd_open"])
def test_unvalidated_fixed_dof_combinations_stay_eager(case, simulation, device_random):
    """Opening fixed NVE/nm_gle graphs does not open other combinations."""

    xml = write_input(case, HARMONIC).replace(
        "<motion mode='dynamics'>", "<motion mode='dynamics'><fixatoms>[1]</fixatoms>"
    )
    with simulation(xml, **CUDA, jit=True) as sim:
        assert graph_step(sim) is None


@cuda
def test_fixed_nmgleg_still_rejected(simulation):
    """The existing algorithmic restriction on global centroid GLE is retained."""

    xml = fixed_dof_input(4, "nvt").replace('mode="nm_gle"', 'mode="nm_gle_g"')
    xml = xml.replace("</thermostat>", "<tau>1.0</tau></thermostat>")
    with pytest.raises(ValueError, match="Fixed atoms and global thermostat"):
        with simulation(xml, **CUDA, jit=True):
            pass
